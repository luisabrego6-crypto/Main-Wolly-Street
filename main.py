from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
import os
import random
import signal
import statistics
import time
from typing import Any, Dict, Final, List, Optional, Tuple
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

try:
  import feedparser
except Exception:
  feedparser = None

try:
  import yfinance as yf
except Exception:
  yf = None

try:
  import redis
except Exception:
  redis = None

from google import genai
from google.genai import types
import pandas as pd
import requests

BUILD_TAG: Final[str] = "MAIN-WOLLY-STREET-V11-DISCORD-EOD"
FAST_MONITOR_INTERVAL_SEC: Final[int] = 60
FULL_DEBATE_INTERVAL_SEC: Final[int] = 900


# ==============================================================================
# 1. MULTI-KEY CLIENT POOL & MODEL CONFIGURATION (429/503 KEY ROTATION)
# ==============================================================================
MODEL_CANDIDATES: Final[List[str]] = [
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
]

_DISCOVERED_MODELS: Optional[List[str]] = None


def utc_now() -> str:
  return datetime.now(timezone.utc).isoformat()


def current_fx_session_date() -> str:
  """Returns the active FX trading date (rolls over at 17:00 America/New_York)."""
  now_et = datetime.now(ZoneInfo("America/New_York"))
  session_dt = now_et + timedelta(hours=7) if now_et.hour >= 17 else now_et
  return session_dt.strftime("%Y-%m-%d")


def _clean_secret(val: Optional[str]) -> str:
  if not val:
    return ""
  return val.strip().strip('"').strip("'").strip()


class GeminiKeyRotator:
  """Discovers all Gemini API keys in Railway env vars and rotates across them on 429/503."""

  def __init__(self) -> None:
    self.keys: List[Tuple[str, str]] = self._discover_all_keys()
    if not self.keys:
      visible_vars = sorted(
          [k for k in os.environ.keys() if not k.startswith("RAILWAY_")]
      )
      raise RuntimeError(
          "Missing Gemini API keys in container environment. Visible non-system"
          f" variables: {visible_vars}. Add GOOGLE_API_KEY (and optional"
          " GOOGLE_API_KEY_2, etc.) in Railway Variables and click Deploy."
      )
    self._clients: List[Tuple[str, genai.Client]] = [
        (label, genai.Client(api_key=key)) for label, key in self.keys
    ]
    self._index: int = 0
    print(
        f"[Auth] Loaded {len(self._clients)} Gemini API key(s) for rotation:"
        f" {[label for label, _ in self._clients]}",
        flush=True,
    )

  def _discover_all_keys(self) -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    seen_values = set()

    def _add_candidate(label: str, raw_val: Optional[str]) -> None:
      cleaned = _clean_secret(raw_val)
      if not cleaned:
        return
      parts = [p.strip().strip('"').strip("'") for p in cleaned.split(",")]
      for idx, part in enumerate(parts):
        if part and part not in seen_values:
          seen_values.add(part)
          tag = label if len(parts) == 1 else f"{label}[{idx + 1}]"
          found.append((tag, part))

    base_prefixes = (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_GEMINI_API_KEY",
        "GENAI_API_KEY",
        "GOOGLE_API_KEYS",
        "GEMINI_API_KEYS",
    )
    for base in base_prefixes:
      _add_candidate(base, os.environ.get(base))
      for i in range(1, 21):
        _add_candidate(f"{base}_{i}", os.environ.get(f"{base}_{i}"))

    for env_name in sorted(os.environ.keys()):
      upper_name = env_name.upper().strip()
      if upper_name.startswith("RAILWAY_"):
        continue
      raw_val = _clean_secret(os.environ.get(env_name))
      if not raw_val:
        continue
      if raw_val.startswith("AIza") or (
          ("GEMINI" in upper_name or "GOOGLE" in upper_name)
          and "KEY" in upper_name
      ):
        _add_candidate(env_name, raw_val)

    return found

  @property
  def primary_client(self) -> genai.Client:
    return self._clients[0][1]

  def iter_clients_round_robin(self) -> List[Tuple[str, genai.Client]]:
    total = len(self._clients)
    start = self._index % total
    self._index = (self._index + 1) % total
    return [self._clients[(start + offset) % total] for offset in range(total)]


def get_gemini_rotator() -> GeminiKeyRotator:
  return GeminiKeyRotator()


def _get_active_model_list(rotator: GeminiKeyRotator) -> List[str]:
  global _DISCOVERED_MODELS
  if _DISCOVERED_MODELS is not None:
    return _DISCOVERED_MODELS

  candidates = list(MODEL_CANDIDATES)
  try:
    for m in rotator.primary_client.models.list():
      name = getattr(m, "name", "") or ""
      short_name = name.replace("models/", "").strip()
      actions = getattr(m, "supported_actions", []) or []
      if (
          "gemini" in short_name
          and "generateContent" in actions
          and "embedding" not in short_name
          and "image" not in short_name
          and "tts" not in short_name
          and "live" not in short_name
          and short_name not in candidates
      ):
        candidates.append(short_name)
  except Exception as exc:
    print(f"[Model Discovery Note] {exc}", flush=True)

  _DISCOVERED_MODELS = candidates
  print(f"[Models Active] {candidates[:6]}", flush=True)
  return candidates


def _is_rate_or_transient_error(exc: Exception) -> bool:
  msg = str(exc).upper()
  return any(
      code in msg
      for code in (
          "429",
          "503",
          "RESOURCE_EXHAUSTED",
          "UNAVAILABLE",
          "RATE LIMIT",
          "QUOTA",
          "OVERLOADED",
      )
  )


def generate_with_fallback(
    rotator: GeminiKeyRotator,
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.2,
    response_json: bool = False,
) -> str:
  config = types.GenerateContentConfig(
      system_instruction=system_instruction,
      temperature=temperature,
      response_mime_type="application/json" if response_json else "text/plain",
  )
  models = _get_active_model_list(rotator)
  last_error: Optional[Exception] = None

  for model_name in models:
    rotated_clients = rotator.iter_clients_round_robin()
    for key_label, client in rotated_clients:
      try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        if response and response.text:
          return response.text.strip()
      except Exception as exc:
        last_error = exc
        err_str = str(exc)
        if _is_rate_or_transient_error(exc):
          print(
              f"[Key Rotate] {key_label} hit 429/503 on {model_name} — switching"
              " to next key...",
              flush=True,
          )
          time.sleep(0.5)
          continue
        if "404" in err_str or "NOT_FOUND" in err_str.upper():
          print(
              f"[Model Skip] {model_name} unavailable ({exc}) — trying next"
              " model...",
              flush=True,
          )
          break
        print(
            f"[Fallback warning] {key_label} / {model_name} failed: {exc}",
            flush=True,
        )
        continue

  raise RuntimeError(
      f"All Gemini keys and model attempts failed. Last error: {last_error}"
  )


def parse_json_safe(raw_text: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
  cleaned = raw_text.strip()
  if cleaned.startswith("```"):
    lines = cleaned.splitlines()
    if lines and lines[0].startswith("```"):
      lines = lines[1:]
    if lines and lines[-1].strip() == "```":
      lines = lines[:-1]
    cleaned = "\n".join(lines).strip()
  try:
    data = json.loads(cleaned)
    return data if isinstance(data, dict) else fallback
  except Exception:
    return fallback


# ==============================================================================
# 2. CLEAN 40-SOURCE INSTITUTIONAL WATCHLIST
# ==============================================================================
SOURCES_40: Dict[str, str] = {
    "Federal Reserve": "[https://www.federalreserve.gov/feeds/press_all.xml](https://www.federalreserve.gov/feeds/press_all.xml)",
    "Bank of England": "[https://www.bankofengland.co.uk/rss/news](https://www.bankofengland.co.uk/rss/news)",
    "Bank of Japan": "[https://www.boj.or.jp/en/rss/whatsnew.xml](https://www.boj.or.jp/en/rss/whatsnew.xml)",
    "Reserve Bank of Australia": "[https://www.rba.gov.au/rss/rss-cb-media-releases.xml](https://www.rba.gov.au/rss/rss-cb-media-releases.xml)",
    "Bank of Canada": "[https://www.bankofcanada.ca/feed/](https://www.bankofcanada.ca/feed/)",
    "BIS Central Bank Speeches": "[https://www.bis.org/doclist/cbspeeches.rss](https://www.bis.org/doclist/cbspeeches.rss)",
    "ECB Monetary Policy (News)": "[https://news.google.com/rss/search?q=site:ecb.europa.eu+when:2d&hl=en-US&gl=US&ceid=US:en](https://news.google.com/rss/search?q=site:ecb.europa.eu+when:2d&hl=en-US&gl=US&ceid=US:en)",
    "Swiss National Bank (News)": "[https://news.google.com/rss/search?q=Swiss+National+Bank+interest+rate+when:3d&hl=en-US&gl=US&ceid=US:en](https://news.google.com/rss/search?q=Swiss+National+Bank+interest+rate+when:3d&hl=en-US&gl=US&ceid=US:en)",
    "FXStreet News": "[https://www.fxstreet.com/rss/news](https://www.fxstreet.com/rss/news)",
    "FXStreet Analysis": "[https://www.fxstreet.com/rss/analysis](https://www.fxstreet.com/rss/analysis)",
    "InvestingLive (ForexLive)": "[https://investinglive.com/feed/](https://investinglive.com/feed/)",
    "DailyForex News": "[https://www.dailyforex.com/rss/forexnews.xml](https://www.dailyforex.com/rss/forexnews.xml)",
    "DailyForex Fundamental": "[https://www.dailyforex.com/rss/fundamentalanalysis.xml](https://www.dailyforex.com/rss/fundamentalanalysis.xml)",
    "Myfxbook Forex News": "[https://www.myfxbook.com/rss/latest-forex-news](https://www.myfxbook.com/rss/latest-forex-news)",
    "Forex Factory (News)": "[https://news.google.com/rss/search?q=site:forexfactory.com+when:2d&hl=en-US&gl=US&ceid=US:en](https://news.google.com/rss/search?q=site:forexfactory.com+when:2d&hl=en-US&gl=US&ceid=US:en)",
    "ActionForex": "[https://www.actionforex.com/feed/](https://www.actionforex.com/feed/)",
    "EarnForex": "[https://www.earnforex.com/feed/](https://www.earnforex.com/feed/)",
    "LeapRate FX": "[https://www.leaprate.com/feed/](https://www.leaprate.com/feed/)",
    "Financial Times Central Banks": "[https://www.ft.com/central-banks?format=rss](https://www.ft.com/central-banks?format=rss)",
    "Reuters Business & Markets": "[https://news.google.com/rss/search?q=site:reuters.com+markets+OR+forex+when:1d&hl=en-US&gl=US&ceid=US:en](https://news.google.com/rss/search?q=site:reuters.com+markets+OR+forex+when:1d&hl=en-US&gl=US&ceid=US:en)",
    "Bloomberg Markets": "[https://news.google.com/rss/search?q=site:bloomberg.com+currencies+OR+rates+when:1d&hl=en-US&gl=US&ceid=US:en](https://news.google.com/rss/search?q=site:bloomberg.com+currencies+OR+rates+when:1d&hl=en-US&gl=US&ceid=US:en)",
    "Wall Street Journal Markets": "[https://feeds.a.dj.com/rss/RSSMarketsMain.xml](https://feeds.a.dj.com/rss/RSSMarketsMain.xml)",
    "CNBC Finance": "[https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664](https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664)",
    "MarketWatch Top Stories": "[https://feeds.marketwatch.com/marketwatch/topstories/](https://feeds.marketwatch.com/marketwatch/topstories/)",
    "Yahoo Finance": "[https://finance.yahoo.com/news/rssindex](https://finance.yahoo.com/news/rssindex)",
    "Investing.com News": "[https://www.investing.com/rss/news.rss](https://www.investing.com/rss/news.rss)",
    "Seeking Alpha Market News": "[https://seekingalpha.com/market_currents.xml](https://seekingalpha.com/market_currents.xml)",
    "ZeroHedge Macro": "[https://feeds.feedburner.com/zerohedge/feed](https://feeds.feedburner.com/zerohedge/feed)",
    "BBC World News": "[https://feeds.bbci.co.uk/news/world/rss.xml](https://feeds.bbci.co.uk/news/world/rss.xml)",
    "Al Jazeera Global": "[https://www.aljazeera.com/xml/rss/all.xml](https://www.aljazeera.com/xml/rss/all.xml)",
    "The Economist Finance": "[https://www.economist.com/finance-and-economics/rss.xml](https://www.economist.com/finance-and-economics/rss.xml)",
    "Politico Global": "[https://rss.politico.com/politics-news.xml](https://rss.politico.com/politics-news.xml)",
    "AP Top World News": "[https://news.google.com/rss/search?q=site:apnews.com+economy+OR+geopolitics+when:1d&hl=en-US&gl=US&ceid=US:en](https://news.google.com/rss/search?q=site:apnews.com+economy+OR+geopolitics+when:1d&hl=en-US&gl=US&ceid=US:en)",
    "Nikkei Asia Economy": "[https://news.google.com/rss/search?q=site:asia.nikkei.com+economy+OR+yen+when:2d&hl=en-US&gl=US&ceid=US:en](https://news.google.com/rss/search?q=site:asia.nikkei.com+economy+OR+yen+when:2d&hl=en-US&gl=US&ceid=US:en)",
    "TechCrunch": "[https://techcrunch.com/feed/](https://techcrunch.com/feed/)",
    "The Verge": "[https://www.theverge.com/rss/index.xml](https://www.theverge.com/rss/index.xml)",
    "Ars Technica": "[https://feeds.arstechnica.com/arstechnica/index](https://feeds.arstechnica.com/arstechnica/index)",
    "Wired Business": "[https://www.wired.com/feed/category/business/latest/rss](https://www.wired.com/feed/category/business/latest/rss)",
    "Semiconductor Engineering": "[https://semiengineering.com/feed/](https://semiengineering.com/feed/)",
    "EE Times": "[https://www.eetimes.com/feed/](https://www.eetimes.com/feed/)",
}


# ==============================================================================
# 3. STATE MANAGER & MEMORY BOT (REDIS + LOCAL JSON RECOVERY)
# ==============================================================================
DATA_DIR = "/app/data" if os.path.isdir("/app/data") else "."
MEMORY_FILE = os.path.join(DATA_DIR, "forex_ecosystem_memory.json")
SHADOW_MEMORY_FILE = os.path.join(DATA_DIR, "forex_shadow_memory.json")


class DecentralizedStateStore:
  """State Manager: Persists checkpoints, telemetry, proposals, and heartbeats to Redis."""

  def __init__(
      self,
      namespace: str = "live",
      fallback_file: str = MEMORY_FILE,
  ) -> None:
    self.namespace = namespace
    self.fallback_file = fallback_file
    self.redis_url = _clean_secret(os.environ.get("REDIS_URL"))
    self.client = None
    self.redis_connected = False
    self.last_save_latency_ms = 0.0

    if self.redis_url and redis is not None:
      try:
        self.client = redis.Redis.from_url(
            self.redis_url,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        self.client.ping()
        self.redis_connected = True
        print(
            f"[StateManager:{self.namespace}] Connected to Redis.",
            flush=True,
        )
      except Exception as exc:
        print(
            f"[StateManager:{self.namespace}] Redis unavailable ({exc}) — using"
            " local JSON persistence.",
            flush=True,
        )
        self.client = None

  def _key(self, suffix: str) -> str:
    return f"wally_fx:{self.namespace}:{suffix}"

  def publish_heartbeat(
      self,
      liveness: bool = True,
      readiness: bool = True,
      cycle_stage: str = "IDLE",
      open_positions_count: int = 0,
      max_expected_delay_sec: int = 300,
  ) -> None:
    payload = {
        "timestamp_unix": time.time(),
        "timestamp_utc": utc_now(),
        "liveness": liveness,
        "readiness": readiness,
        "cycle_stage": cycle_stage,
        "open_positions": open_positions_count,
        "max_expected_delay_sec": max_expected_delay_sec,
        "build_tag": BUILD_TAG,
    }
    if self.client is not None:
      try:
        self.client.set(self._key("heartbeat"), json.dumps(payload), ex=2400)
      except Exception as exc:
        print(f"[Heartbeat Warning] Redis write failed: {exc}", flush=True)

  def save_checkpoint(self, stage: str, state_dict: Dict[str, Any]) -> None:
    t0 = time.time()
    checkpoint = {
        "saved_at": utc_now(),
        "stage": stage,
        "state": state_dict,
    }
    if self.client is not None:
      try:
        self.client.set(self._key("checkpoint"), json.dumps(checkpoint))
        self.redis_connected = True
      except Exception as exc:
        self.redis_connected = False
        print(f"[Checkpoint Warning] Redis save failed: {exc}", flush=True)

    try:
      with open(self.fallback_file, "w", encoding="utf-8") as f:
        json.dump(state_dict, f, indent=2)
    except Exception as exc:
      print(f"[Checkpoint Warning] Disk save failed: {exc}", flush=True)
    self.last_save_latency_ms = round((time.time() - t0) * 1000, 1)

  def load_state(self) -> Dict[str, Any]:
    if self.client is not None:
      try:
        raw = self.client.get(self._key("checkpoint"))
        if raw:
          parsed = json.loads(raw)
          if isinstance(parsed, dict) and "state" in parsed:
            print(
                f"[StateManager:{self.namespace}] Recovered state from Redis"
                f" checkpoint (stage={parsed.get('stage')}).",
                flush=True,
            )
            return parsed["state"]
      except Exception as exc:
        print(
            f"[StateManager:{self.namespace}] Redis load failed: {exc}",
            flush=True,
        )

    if os.path.exists(self.fallback_file):
      try:
        with open(self.fallback_file, "r", encoding="utf-8") as f:
          return json.load(f)
      except Exception:
        pass
    return {}

  def get_watchdog_telemetry(self) -> Dict[str, Any]:
    """Reads Watchdog status/restart telemetry from Redis if available."""
    if self.client is not None:
      try:
        raw = self.client.get(self._key("watchdog_stats"))
        if raw:
          return json.loads(raw)
      except Exception:
        pass
    return {"restarts_24h": 0, "emergency_flattens": 0, "status": "HEALTHY"}


# ==============================================================================
# 4. PORTFOLIO, RISK-ADJUSTED METRICS & MEMORY BOT DATA MODELS
# ==============================================================================
@dataclass
class Position:
  position_id: str
  pair: str
  side: str
  initial_units: float
  remaining_units: float
  entry_price: float
  stop_loss: float
  take_profit: float
  atr_at_entry: float
  regime_at_entry: str
  scaled_out: bool = False
  realized_partial_pnl: float = 0.0
  opened_at: str = field(default_factory=utc_now)
  agent_attribution: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PortfolioState:
  cash_usd: float = 10000.0
  equity_usd: float = 10000.0
  peak_equity_usd: float = 10000.0
  session_start_equity_usd: float = 10000.0
  daily_realized_pnl: float = 0.0
  daily_trading_date: str = field(default_factory=current_fx_session_date)
  last_eod_date: str = ""
  last_discord_report_date: str = ""
  positions: List[Dict[str, Any]] = field(default_factory=list)
  trade_history: List[Dict[str, Any]] = field(default_factory=list)
  daily_returns_history: List[Dict[str, Any]] = field(default_factory=list)

  def ensure_current_session(self) -> None:
    """Resets daily_realized_pnl only when a new FX trading day begins at 17:00 ET."""
    active_session = current_fx_session_date()
    if self.daily_trading_date != active_session:
      # Archive prior session return before rolling over
      if self.session_start_equity_usd > 0:
        day_ret = self.daily_realized_pnl / self.session_start_equity_usd
        self.daily_returns_history.append({
            "date": self.daily_trading_date,
            "pnl_usd": round(self.daily_realized_pnl, 2),
            "return_pct": round(day_ret * 100, 4),
        })
      self.daily_trading_date = active_session
      self.daily_realized_pnl = 0.0
      self.session_start_equity_usd = max(self.equity_usd, 1.0)


@dataclass
class EcosystemMemory:
  """Memory Bot: Stores rules, weights, regime stats, telemetry, and agent proposals."""

  portfolio: PortfolioState = field(default_factory=PortfolioState)
  learned_rules: List[str] = field(default_factory=list)
  agent_weights: Dict[str, float] = field(
      default_factory=lambda: {
          "AnalystAgent": 1.0,
          "RiskManagerAgent": 1.0,
          "PortfolioManagerAgent": 1.0,
      }
  )
  attribution_ledger: List[Dict[str, Any]] = field(default_factory=list)
  debate_logs: List[Dict[str, Any]] = field(default_factory=list)
  prompt_refinements: Dict[str, str] = field(default_factory=dict)
  error_repository: List[Dict[str, Any]] = field(default_factory=list)
  regime_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
  module_telemetry: Dict[str, Any] = field(default_factory=dict)
  agent_proposals: List[Dict[str, Any]] = field(default_factory=list)

  @classmethod
  def load(cls, store: DecentralizedStateStore) -> "EcosystemMemory":
    data = store.load_state()
    if not data:
      return cls()
    p_data = data.get("portfolio", {})
    portfolio = PortfolioState(
        cash_usd=float(p_data.get("cash_usd", 10000.0)),
        equity_usd=float(p_data.get("equity_usd", 10000.0)),
        peak_equity_usd=float(p_data.get("peak_equity_usd", 10000.0)),
        session_start_equity_usd=float(
            p_data.get(
                "session_start_equity_usd", p_data.get("equity_usd", 10000.0)
            )
        ),
        daily_realized_pnl=float(p_data.get("daily_realized_pnl", 0.0)),
        daily_trading_date=str(
            p_data.get("daily_trading_date", current_fx_session_date())
        ),
        last_eod_date=str(p_data.get("last_eod_date", "")),
        last_discord_report_date=str(
            p_data.get("last_discord_report_date", "")
        ),
        positions=list(p_data.get("positions", [])),
        trade_history=list(p_data.get("trade_history", [])),
        daily_returns_history=list(
            p_data.get("daily_returns_history", [])[-252:]
        ),
    )
    portfolio.ensure_current_session()

    default_weights = {
        "AnalystAgent": 1.0,
        "RiskManagerAgent": 1.0,
        "PortfolioManagerAgent": 1.0,
    }
    loaded_weights = data.get("agent_weights", {})
    if isinstance(loaded_weights, dict):
      default_weights.update({k: float(v) for k, v in loaded_weights.items()})

    return cls(
        portfolio=portfolio,
        learned_rules=list(data.get("learned_rules", [])),
        agent_weights=default_weights,
        attribution_ledger=list(data.get("attribution_ledger", [])[-100:]),
        debate_logs=list(data.get("debate_logs", [])[-50:]),
        prompt_refinements=dict(data.get("prompt_refinements", {})),
        error_repository=list(data.get("error_repository", [])[-50:]),
        regime_stats=dict(data.get("regime_stats", {})),
        module_telemetry=dict(data.get("module_telemetry", {})),
        agent_proposals=list(data.get("agent_proposals", [])[-25:]),
    )

  def to_dict(self) -> Dict[str, Any]:
    return {
        "portfolio": asdict(self.portfolio),
        "learned_rules": self.learned_rules[-25:],
        "agent_weights": self.agent_weights,
        "attribution_ledger": self.attribution_ledger[-100:],
        "debate_logs": self.debate_logs[-50:],
        "prompt_refinements": self.prompt_refinements,
        "error_repository": self.error_repository[-50:],
        "regime_stats": self.regime_stats,
        "module_telemetry": self.module_telemetry,
        "agent_proposals": self.agent_proposals[-25:],
    }

  def save(self, store: DecentralizedStateStore, stage: str = "COMPLETE") -> None:
    store.save_checkpoint(stage, self.to_dict())


class RiskAdjustedMetricsEngine:
  """Computes Sharpe Ratio, Sortino Ratio, Profit Factor, and Expectancy."""

  @staticmethod
  def compute_metrics(memory: EcosystemMemory) -> Dict[str, Any]:
    closed_trades = [
        t
        for t in memory.portfolio.trade_history
        if t.get("status") == "CLOSED" and "realized_pnl" in t
    ]
    pnls = [float(t["realized_pnl"]) for t in closed_trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]

    total_trades = len(pnls)
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (
        round(gross_profit / gross_loss, 2)
        if gross_loss > 0
        else (round(gross_profit, 2) if gross_profit > 0 else 0.0)
    )
    expectancy_usd = round(sum(pnls) / total_trades, 2) if total_trades > 0 else 0.0

    # Build return series from daily_returns_history + current session, or trade returns
    daily_rets = [
        float(d["return_pct"]) / 100.0
        for d in memory.portfolio.daily_returns_history
    ]
    if memory.portfolio.session_start_equity_usd > 0:
      daily_rets.append(
          memory.portfolio.daily_realized_pnl
          / memory.portfolio.session_start_equity_usd
      )

    if len(daily_rets) >= 3:
      returns_series = daily_rets
      annual_factor = math.sqrt(252)
    elif len(pnls) >= 2:
      base_eq = max(memory.portfolio.session_start_equity_usd, 1000.0)
      returns_series = [p / base_eq for p in pnls]
      annual_factor = math.sqrt(252)
    else:
      returns_series = []
      annual_factor = 1.0

    sharpe_ratio = 0.0
    sortino_ratio = 0.0
    if len(returns_series) >= 2:
      mean_ret = statistics.mean(returns_series)
      std_dev = statistics.stdev(returns_series)
      if std_dev > 1e-9:
        sharpe_ratio = round((mean_ret / std_dev) * annual_factor, 2)

      # Downside deviation using target return T = 0
      downside_sq = [min(0.0, r) ** 2 for r in returns_series]
      downside_dev = math.sqrt(sum(downside_sq) / len(downside_sq))
      if downside_dev > 1e-9:
        sortino_ratio = round((mean_ret / downside_dev) * annual_factor, 2)
      elif mean_ret > 0:
        sortino_ratio = 9.99

    return {
        "total_closed_trades": total_trades,
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": profit_factor,
        "expectancy_usd": expectancy_usd,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
    }


# ==============================================================================
# 5. MARKET INTELLIGENCE & RISK MODELING ENGINES
# ==============================================================================
class RegimeClassificationModule:
  """Classifies live market regime (TRENDING, RANGING, HIGH_VOL_BREAKDOWN) from OHLC data."""

  def classify(self, pair: str, df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    pip_size = 0.01 if "JPY" in pair else 0.0001
    if df is None or df.empty or len(df) < 20:
      return {
          "regime": "RANGING",
          "strategy_mode": "MEAN_REVERSION",
          "atr": round(15 * pip_size, 5),
          "atr_pips": 15.0,
          "trend_strength": 0.0,
          "volatility_ratio": 1.0,
      }

    closes = df["Close"].astype(float)
    highs = df["High"].astype(float)
