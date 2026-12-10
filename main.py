from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
import os
import random
import signal
import statistics
import tempfile
import threading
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

BUILD_TAG: Final[str] = "MAIN-WOLLY-STREET-V12-SHUTDOWN-FIX"
FAST_MONITOR_INTERVAL_SEC: Final[int] = 60
FULL_DEBATE_INTERVAL_SEC: Final[int] = 900
SHUTDOWN_EVENT = threading.Event()


# ==============================================================================
# 1. MULTI-KEY CLIENT POOL & GEMINI 4 MODEL CONFIGURATION (429/503 KEY ROTATION)
# ==============================================================================
MODEL_CANDIDATES: Final[List[str]] = [
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
]

ALLOWED_GEMINI_4_MODELS: Final[Tuple[str, ...]] = (
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
)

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


def _interruptible_sleep(seconds: float) -> None:
  deadline = time.monotonic() + max(0.0, seconds)
  while not SHUTDOWN_EVENT.is_set():
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      break
    SHUTDOWN_EVENT.wait(timeout=min(1.0, remaining))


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
  """Verifies active Gemini 4 models against the API while strictly excluding deprecated/older models."""
  global _DISCOVERED_MODELS
  if _DISCOVERED_MODELS is not None:
    return _DISCOVERED_MODELS

  available_on_api = set()
  try:
    for m in rotator.primary_client.models.list():
      name = getattr(m, "name", "") or ""
      short_name = name.replace("models/", "").strip()
      actions = getattr(m, "supported_actions", []) or []
      if short_name in ALLOWED_GEMINI_4_MODELS and "generateContent" in actions:
        available_on_api.add(short_name)
  except Exception as exc:
    print(f"[Model Discovery Note] {exc}", flush=True)

  if available_on_api:
    active = [m for m in MODEL_CANDIDATES if m in available_on_api]
  else:
    active = list(MODEL_CANDIDATES)

  _DISCOVERED_MODELS = active
  print(f"[Models Active - Gemini 4 Only] {active}", flush=True)
  return active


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
    if SHUTDOWN_EVENT.is_set():
      raise RuntimeError("Shutdown requested during model generation.")
    rotated_clients = rotator.iter_clients_round_robin()
    for key_label, client in rotated_clients:
      if SHUTDOWN_EVENT.is_set():
        raise RuntimeError("Shutdown requested during model generation.")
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
          _interruptible_sleep(0.5)
          continue
        if (
            "404" in err_str
            or "NOT_FOUND" in err_str.upper()
            or "PERMISSION_DENIED" in err_str.upper()
            or "403" in err_str
        ):
          print(
              f"[Model Skip] {model_name} unavailable on {key_label} ({exc}) —"
              " stepping to next Gemini 4 model...",
              flush=True,
          )
          break
        print(
            f"[Fallback warning] {key_label} / {model_name} failed: {exc}",
            flush=True,
        )
        continue

  raise RuntimeError(
      f"All Gemini 4 keys and model attempts failed. Last error: {last_error}"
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
# 3. ATOMIC STATE MANAGER & MEMORY BOT (REDIS + ATOMIC JSON RECOVERY)
# ==============================================================================
DATA_DIR = "/app/data" if os.path.isdir("/app/data") else "."
MEMORY_FILE = os.path.join(DATA_DIR, "forex_ecosystem_memory.json")
SHADOW_MEMORY_FILE = os.path.join(DATA_DIR, "forex_shadow_memory.json")


class DecentralizedStateStore:
  """State Manager: Atomic JSON writes + Redis checkpoint & heartbeat persistence."""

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
            " atomic local JSON persistence.",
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

  def _atomic_write_json(self, path: str, data: Dict[str, Any]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(
        dir=directory, prefix=".tmp_wally_", suffix=".json"
    )
    try:
      with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
        json.dump(data, tmp_f, indent=2)
        tmp_f.flush()
        os.fsync(tmp_f.fileno())
      os.replace(tmp_path, path)
    except Exception:
      if os.path.exists(tmp_path):
        try:
          os.remove(tmp_path)
        except Exception:
          pass
      raise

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
      self._atomic_write_json(self.fallback_file, state_dict)
    except Exception as exc:
      print(f"[Checkpoint Warning] Atomic disk save failed: {exc}", flush=True)
    self.last_save_latency_ms = round((time.time() - t0) * 1000, 1)

  def load_state(self) -> Dict[str, Any]:
    if self.client is not None:
      try:
        raw = self.client.get(self._key("checkpoint"))
        if raw:
          parsed = json.loads(raw)
          if isinstance(parsed, dict) and isinstance(parsed.get("state"), dict):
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
          loaded = json.load(f)
          if isinstance(loaded, dict):
            return loaded
      except Exception as exc:
        print(
            f"[StateManager:{self.namespace}] Fallback file corrupt/unreadable"
            f" ({exc}); starting clean.",
            flush=True,
        )
    return {}

  def get_watchdog_telemetry(self) -> Dict[str, Any]:
    if self.client is not None:
      try:
        raw = self.client.get(self._key("watchdog_stats"))
        if raw:
          return json.loads(raw)
      except Exception:
        pass
    return {"restarts_24h": 0, "emergency_flattens": 0, "status": "HEALTHY"}

  def close_connections(self) -> None:
    if self.client is not None:
      try:
        self.client.close()
      except Exception:
        pass


# ==============================================================================
# 4. PORTFOLIO, RISK-ADJUSTED METRICS & RULE-TRACKED MEMORY MODELS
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
  risk_budget_usd: float = 0.0
  usd_per_price_unit: float = 1.0
  spread_pips_at_entry: float = 0.0
  slippage_pips_at_entry: float = 0.0
  active_rule_ids: List[str] = field(default_factory=list)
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
  margin_used_usd: float = 0.0
  margin_available_usd: float = 10000.0
  financing_usd: float = 0.0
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
  """Memory Bot: Tracks rules with A/B performance stats, weights, regime stats & telemetry."""

  portfolio: PortfolioState = field(default_factory=PortfolioState)
  learned_rules: List[str] = field(default_factory=list)
  rule_ledger: Dict[str, Dict[str, Any]] = field(default_factory=dict)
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
        cash_usd=float(p_data.get("cash_usd", 1000
