from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
import os
import random
import re
import signal
import statistics
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Final, List, Optional, Set, Tuple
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
# 1. AI STUDIO 4-KEY ROTATOR & GEMINI 4 MODEL CONFIGURATION (429/503 ROTATION)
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

STUDIO_KEY_ENV_NAMES: Final[Tuple[str, ...]] = (
    "GOOGLE_API_KEY_1",
    "GOOGLE_API_KEY_2",
    "GOOGLE_API_KEY_3",
    "GOOGLE_API_KEY_4",
    "GEMINI_API_KEY_1",
    "GEMINI_API_KEY_2",
    "GEMINI_API_KEY_3",
    "GEMINI_API_KEY_4",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEYS",
    "GEMINI_API_KEYS",
)

_DISCOVERED_MODELS: Optional[List[str]] = None
_ROTATOR_SINGLETON: Optional["GeminiKeyRotator"] = None
_ROTATOR_LOCK = threading.Lock()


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
  """Rotates across up to 4 Google AI Studio API keys on 429/503 errors."""

  MAX_KEYS: Final[int] = 4

  def __init__(self) -> None:
    self.keys: List[Tuple[str, str]] = self._discover_studio_keys()
    if not self.keys:
      visible_vars = sorted(
          [k for k in os.environ.keys() if not k.startswith("RAILWAY_")]
      )
      raise RuntimeError(
          "Missing Google AI Studio API keys. Set up to 4 keys via"
          " GOOGLE_API_KEY_1..4 (or GEMINI_API_KEY_1..4 / GOOGLE_API_KEY) in"
          f" environment variables. Visible non-system vars: {visible_vars}"
      )
    self._clients: List[Tuple[str, genai.Client]] = [
        (label, genai.Client(api_key=key)) for label, key in self.keys
    ]
    self._index: int = 0
    print(
        f"[Auth] Loaded {len(self._clients)} AI Studio key(s) for rotation:"
        f" {[label for label, _ in self._clients]}",
        flush=True,
    )

  def _discover_studio_keys(self) -> List[Tuple[str, str]]:
    found: List[Tuple[str, str]] = []
    seen_values = set()

    def _add_candidate(label: str, raw_val: Optional[str]) -> None:
      if len(found) >= self.MAX_KEYS:
        return
      cleaned = _clean_secret(raw_val)
      if not cleaned:
        return
      parts = [p.strip().strip('"').strip("'") for p in cleaned.split(",")]
      for idx, part in enumerate(parts):
        if len(found) >= self.MAX_KEYS:
          break
        if part and part not in seen_values:
          seen_values.add(part)
          tag = label if len(parts) == 1 else f"{label}[{idx + 1}]"
          found.append((tag, part))

    for env_name in STUDIO_KEY_ENV_NAMES:
      _add_candidate(env_name, os.environ.get(env_name))
      if len(found) >= self.MAX_KEYS:
        break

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
  global _ROTATOR_SINGLETON
  if _ROTATOR_SINGLETON is None:
    with _ROTATOR_LOCK:
      if _ROTATOR_SINGLETON is None:
        _ROTATOR_SINGLETON = GeminiKeyRotator()
  return _ROTATOR_SINGLETON


def _get_active_model_list(rotator: GeminiKeyRotator) -> List[str]:
  """Verifies active Gemini 4 models against the AI Studio API."""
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
  print(f"[Models Active - AI Studio / Gemini 4] {active}", flush=True)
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
              " to next AI Studio key...",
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
      f"All AI Studio keys and model attempts failed. Last error: {last_error}"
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
_MD_LINK_RE = re.compile(r"^\[([^\]]+)\]\(([^)]+)\)$")


def clean_source_url(raw_url: str) -> str:
  text = (raw_url or "").strip()
  match = _MD_LINK_RE.match(text)
  if match:
    return (match.group(2) or match.group(1)).strip()
  return text.strip("<>").strip()


RAW_SOURCES_40: Dict[str, str] = {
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

SOURCES_40: Dict[str, str] = {
    name: clean_source_url(url) for name, url in RAW_SOURCES_40.items()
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
        cash_usd=float(p_data.get("cash_usd", 10000.0)),
        equity_usd=float(p_data.get("equity_usd", 10000.0)),
        peak_equity_usd=float(p_data.get("peak_equity_usd", 10000.0)),
        session_start_equity_usd=float(
            p_data.get(
                "session_start_equity_usd", p_data.get("equity_usd", 10000.0)
            )
        ),
        daily_realized_pnl=float(p_data.get("daily_realized_pnl", 0.0)),
        margin_used_usd=float(p_data.get("margin_used_usd", 0.0)),
        margin_available_usd=float(
            p_data.get("margin_available_usd", p_data.get("equity_usd", 10000.0))
        ),
        financing_usd=float(p_data.get("financing_usd", 0.0)),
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
        rule_ledger=dict(data.get("rule_ledger", {})),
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
        "rule_ledger": self.rule_ledger,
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
    expectancy_usd = (
        round(sum(pnls) / total_trades, 2) if total_trades > 0 else 0.0
    )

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
# 5. MULTI-TIMEFRAME TECHNICAL FEATURES, SESSION GUARD & REGIME CLASSIFIER
# ==============================================================================
def compute_usd_per_price_unit(pair: str, spot_price: float) -> float:
  """Converts 1.0 quote-currency price movement per 1 unit into exact USD."""
  clean = pair.upper().replace("=X", "").replace("/", "_")
  if clean.endswith("USD") or clean.endswith("_USD"):
    return 1.0
  if clean.startswith("USD") and spot_price > 0:
    return 1.0 / spot_price
  return 1.0


class SessionAndBlackoutGuard:
  """Blocks entries during 5:00 PM ET rollover, Friday wind-down, and scheduled Tier-1 events."""

  @staticmethod
  def check_trading_window() -> Tuple[bool, str]:
    now_utc = datetime.now(timezone.utc)
    now_et = now_utc.astimezone(ZoneInfo("America/New_York"))

    if (now_et.hour == 16 and now_et.minute >= 55) or (
        now_et.hour == 17 and now_et.minute <= 15
    ):
      return False, "Daily FX rollover liquidity window (16:55-17:15 ET)."

    if now_et.weekday() == 4 and (
        now_et.hour > 15 or (now_et.hour == 15 and now_et.minute >= 30)
    ):
      return False, "Friday pre-weekend gap wind-down (after 15:30 ET)."

    raw_events = _clean_secret(os.environ.get("ECONOMIC_BLACKOUT_UTC"))
    if raw_events:
      for item in raw_events.split(","):
        ts_str = item.strip()
        if not ts_str:
          continue
        try:
          ev_dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
          if ev_dt.tzinfo is None:
            ev_dt = ev_dt.replace(tzinfo=timezone.utc)
          diff_min = abs((now_utc - ev_dt).total_seconds()) / 60.0
          if diff_min <= 20.0:
            return (
                False,
                f"Scheduled Tier-1 macro event blackout ({ts_str}, +/-20m).",
            )
        except Exception:
          continue

    hour_et = now_et.hour
    if 8 <= hour_et < 12:
      session_name = "LONDON_NY_OVERLAP_PEAK"
    elif 3 <= hour_et < 8:
      session_name = "LONDON_SESSION"
    elif 12 <= hour_et < 17:
      session_name = "NEW_YORK_AFTERNOON"
    else:
      session_name = "ASIAN_OFF_PEAK"

    return True, session_name


class RegimeClassificationModule:
  """Computes multi-timeframe (15M, 1H, 4H) technical indicators and market regime."""

  def _compute_rsi(self, closes: pd.Series, period: int = 14) -> float:
    if len(closes) < period + 2:
      return 50.0
    delta = closes.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    last_loss = float(loss.iloc[-1])
    if last_loss <= 1e-10:
      return 100.0
    rs = float(gain.iloc[-1]) / last_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)

  def _trend_bias(self, df: Optional[pd.DataFrame]) -> str:
    if df is None or df.empty or len(df) < 25:
      return "NEUTRAL"
    closes = df["Close"].astype(float)
    ema_9 = float(closes.ewm(span=9, adjust=False).mean().iloc[-1])
    ema_21 = float(closes.ewm(span=21, adjust=False).mean().iloc[-1])
    if ema_9 > ema_21 * 1.0002:
      return "BULLISH"
    if ema_9 < ema_21 * 0.9998:
      return "BEARISH"
    return "NEUTRAL"

  def classify_multi_timeframe(
      self,
      pair: str,
      df_1h: Optional[pd.DataFrame],
      df_4h: Optional[pd.DataFrame] = None,
      df_15m: Optional[pd.DataFrame] = None,
  ) -> Dict[str, Any]:
    pip_size = 0.01 if "JPY" in pair.upper() else 0.0001
    if df_1h is None or df_1h.empty or len(df_1h) < 20:
      return {
          "pair": pair,
          "regime": "RANGING",
          "bias_15m": "NEUTRAL",
          "bias_1h": "NEUTRAL",
          "bias_4h": "NEUTRAL",
          "rsi_1h": 50.0,
          "atr_1h": 0.0,
          "atr_pips_1h": 0.0,
          "spot_price": 0.0,
          "pip_size": pip_size,
          "allow_pullback_entry": False,
      }

    closes_1h = df_1h["Close"].astype(float)
    highs_1h = df_1h["High"].astype(float)
    lows_1h = df_1h["Low"].astype(float)

    prev_close = closes_1h.shift(1)
    tr = pd.concat(
        [
            highs_1h - lows_1h,
            (highs_1h - prev_close).abs(),
            (lows_1h - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_1h = float(tr.rolling(14).mean().iloc[-1])
    if math.isnan(atr_1h) or atr_1h <= 0:
      atr_1h = max(
          float((highs_1h - lows_1h).tail(14).mean()), pip_size * 10.0
      )

    spot_price = float(closes_1h.iloc[-1])
    rsi_1h = float(self._compute_rsi(closes_1h, period=14))
    bias_15m = self._trend_bias(df_15m)
    bias_1h = self._trend_bias(df_1h)
    bias_4h = self._trend_bias(df_4h)

    atr_pips_1h = round(atr_1h / pip_size, 1)
    higher_tf_bull = bias_4h == "BULLISH" and bias_1h in ("BULLISH", "NEUTRAL")
    higher_tf_bear = bias_4h == "BEARISH" and bias_1h in ("BEARISH", "NEUTRAL")

    if higher_tf_bull or (bias_1h == "BULLISH" and bias_15m == "BULLISH"):
      regime = "TRENDING_BULL"
    elif higher_tf_bear or (bias_1h == "BEARISH" and bias_15m == "BEARISH"):
      regime = "TRENDING_BEAR"
    elif atr_pips_1h >= 45.0:
      regime = "HIGH_VOL"
    else:
      regime = "RANGING"

    allow_pullback_entry = (
        (regime == "TRENDING_BULL" and bias_15m != "BEARISH")
        or (regime == "TRENDING_BEAR" and bias_15m != "BULLISH")
        or (regime == "RANGING")
    )

    return {
        "pair": pair,
        "regime": regime,
        "bias_15m": bias_15m,
        "bias_1h": bias_1h,
        "bias_4h": bias_4h,
        "rsi_1h": rsi_1h,
        "atr_1h": atr_1h,
        "atr_pips_1h": atr_pips_1h,
        "spot_price": spot_price,
        "pip_size": pip_size,
        "allow_pullback_entry": allow_pullback_entry,
    }


# ==============================================================================
# 6. WEIGHTED CONSENSUS, CONVICTION SIZING & EXECUTION ENGINE
# ==============================================================================
@dataclass
class TradeExecutionConfig:
  base_risk_pct: float = 0.0075
  max_total_open_risk_pct: float = 0.025
  max_open_positions: int = 3
  min_weighted_score: float = 0.25
  min_avg_confidence: float = 0.35
  stop_atr_mult: float = 1.5
  tp_atr_mult: float = 2.25
  max_spread_to_stop_ratio: float = 0.25
  leverage_factor: float = 20.0


def record_telemetry_event(
    memory: EcosystemMemory,
    stage: str,
    status: str,
    pair: str = "",
    reason: str = "",
) -> None:
  tel = memory.module_telemetry
  funnel = tel.setdefault(
      "funnel_counts",
      {
          "scanned": 0,
          "session_allowed": 0,
          "regime_passed": 0,
          "consensus_approved": 0,
          "executed": 0,
          "hold_low_score": 0,
          "skipped_filter_or_risk": 0,
          "blocked_guardrail": 0,
      },
  )
  reasons = tel.setdefault("rejection_reasons", {})

  if stage == "SCAN":
    funnel["scanned"] = funnel.get("scanned", 0) + 1
  elif stage == "SESSION" and status == "OK":
    funnel["session_allowed"] = funnel.get("session_allowed", 0) + 1
  elif stage == "REGIME" and status == "OK":
    funnel["regime_passed"] = funnel.get("regime_passed", 0) + 1
  elif stage == "CONSENSUS" and status == "OK":
    funnel["consensus_approved"] = funnel.get("consensus_approved", 0) + 1
  elif stage == "EXECUTION" and status == "OPENED":
    funnel["executed"] = funnel.get("executed", 0) + 1

  if status == "HOLD":
    funnel["hold_low_score"] = funnel.get("hold_low_score", 0) + 1
  elif status == "SKIPPED":
    funnel["skipped_filter_or_risk"] = funnel.get("skipped_filter_or_risk", 0) + 1
  elif status == "BLOCKED":
    funnel["blocked_guardrail"] = funnel.get("blocked_guardrail", 0) + 1

  if reason:
    key = f"{status}:{reason}"
    reasons[key] = reasons.get(key, 0) + 1

  tel["last_stage"] = stage
  tel["last_status"] = status
  tel["last_pair"] = pair
  tel["last_reason"] = reason
  tel["last_update_utc"] = utc_now()


def evaluate_weighted_consensus(
    proposals: List[Dict[str, Any]],
    memory: EcosystemMemory,
    cfg: TradeExecutionConfig,
) -> Dict[str, Any]:
  dir_map = {"BUY": 1.0, "LONG": 1.0, "SELL": -1.0, "SHORT": -1.0, "HOLD": 0.0}
  weighted_num = 0.0
  weight_den = 0.0
  conf_num = 0.0
  active_rules: List[str] = []

  for p in proposals:
    agent = str(p.get("agent", "AnalystAgent"))
    action = str(p.get("action", "HOLD")).upper()
    conf = max(0.0, min(1.0, float(p.get("confidence", 0.2))))
    w = max(0.25, min(2.0, float(memory.agent_weights.get(agent, 1.0))))
    direction = dir_map.get(action, 0.0)

    weighted_num += w * direction * conf
    conf_num += w * conf
    weight_den += w
    for rid in p.get("rule_ids", []) or []:
      if rid and rid not in active_rules:
        active_rules.append(str(rid))

  if weight_den <= 0:
    return {
        "action": "HOLD",
        "score": 0.0,
        "confidence": 0.0,
        "reason": "no_agent_weights",
        "rule_ids": [],
    }

  score = round(weighted_num / weight_den, 4)
  avg_conf = round(conf_num / weight_den, 4)

  if avg_conf < cfg.min_avg_confidence and abs(score) < cfg.min_weighted_score:
    return {
        "action": "HOLD",
        "score": score,
        "confidence": avg_conf,
        "reason": f"below_floor(score={score},conf={avg_conf})",
        "rule_ids": active_rules,
    }

  if score >= cfg.min_weighted_score:
    return {
        "action": "BUY",
        "score": score,
        "confidence": avg_conf,
        "reason": f"weighted_buy(score={score},conf={avg_conf})",
        "rule_ids": active_rules,
    }
  if score <= -cfg.min_weighted_score:
    return {
        "action": "SELL",
        "score": score,
        "confidence": avg_conf,
        "reason": f"weighted_sell(score={score},conf={avg_conf})",
        "rule_ids": active_rules,
    }

  return {
      "action": "HOLD",
      "score": score,
      "confidence": avg_conf,
      "reason": f"neutral_score({score})",
      "rule_ids": active_rules,
  }


def _currency_legs(pair: str) -> Set[str]:
  cleaned = pair.upper().replace("=X", "").replace("/", "_").replace("-", "_")
  if "_" in cleaned:
    parts = cleaned.split("_", 1)
    return {parts[0], parts[1]}
  if len(cleaned) >= 6:
    return {cleaned[:3], cleaned[3:6]}
  return {cleaned}


def execute_if_approved(
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    regime_info: Dict[str, Any],
    proposals: List[Dict[str, Any]],
    spread_pips: float = 1.2,
    cfg: TradeExecutionConfig = TradeExecutionConfig(),
) -> Dict[str, Any]:
  pair = str(regime_info.get("pair", "EURUSD=X"))
  memory.portfolio.ensure_current_session()
  record_telemetry_event(memory, "SCAN", "OK", pair=pair)

  allowed, session_or_block = SessionAndBlackoutGuard.check_trading_window()
  if not allowed:
    record_telemetry_event(
        memory, "SESSION", "BLOCKED", pair=pair, reason=session_or_block
    )
    return {"status": "BLOCKED", "reason": session_or_block, "pair": pair}
  record_telemetry_event(
      memory, "SESSION", "OK", pair=pair, reason=session_or_block
  )

  if not regime_info.get("allow_pullback_entry", True):
    reason = f"regime_not_aligned({regime_info.get('regime')})"
    record_telemetry_event(
        memory, "REGIME", "SKIPPED", pair=pair, reason=reason
    )
    return {"status": "SKIPPED", "reason": reason, "pair": pair}
  record_telemetry_event(
      memory, "REGIME", "OK", pair=pair, reason=str(regime_info.get("regime"))
  )

  consensus = evaluate_weighted_consensus(proposals, memory, cfg)
  if consensus["action"] == "HOLD":
    record_telemetry_event(
        memory, "CONSENSUS", "HOLD", pair=pair, reason=consensus["reason"]
    )
    return {
        "status": "HOLD",
        "reason": consensus["reason"],
        "pair": pair,
        "consensus": consensus,
    }
  record_telemetry_event(
      memory, "CONSENSUS", "OK", pair=pair, reason=consensus["reason"]
  )

  open_positions = memory.portfolio.positions
  if len(open_positions) >= cfg.max_open_positions:
    reason = f"max_open_positions({len(open_positions)})"
    record_telemetry_event(
        memory, "EXECUTION", "SKIPPED", pair=pair, reason=reason
    )
    return {"status": "SKIPPED", "reason": reason, "pair": pair}

  target_legs = _currency_legs(pair)
  for pos in open_positions:
    existing_pair = str(pos.get("pair", ""))
    if existing_pair == pair and pos.get("side") == consensus["action"]:
      reason = f"duplicate_direction({pair}_{consensus['action']})"
      record_telemetry_event(
          memory, "EXECUTION", "SKIPPED", pair=pair, reason=reason
      )
      return {"status": "SKIPPED", "reason": reason, "pair": pair}
    if (existing_pair.startswith("USD") and pair.startswith("USD")) or (
        existing_pair.endswith("USD") and pair.endswith("USD")
    ):
      if pos.get("side") == consensus["action"] and len(
          target_legs & _currency_legs(existing_pair)
      ) >= 1:
        reason = f"correlated_usd_exposure({existing_pair})"
        record_telemetry_event(
            memory, "EXECUTION", "SKIPPED", pair=pair, reason=reason
        )
        return {"status": "SKIPPED", "reason": reason, "pair": pair}

  current_open_risk = sum(
      float(p.get("risk_budget_usd", 0.0)) for p in open_positions
  )
  max_open_risk_usd = memory.portfolio.equity_usd * cfg.max_total_open_risk_pct
  remaining_risk_budget = max(0.0, max_open_risk_usd - current_open_risk)
  if remaining_risk_budget <= 1.0:
    reason = "total_open_risk_cap_reached"
    record_telemetry_event(
        memory, "EXECUTION", "SKIPPED", pair=pair, reason=reason
    )
    return {"status": "SKIPPED", "reason": reason, "pair": pair}

  spot_price = float(regime_info.get("spot_price", 0.0))
  atr_1h = float(regime_info.get("atr_1h", 0.0))
  pip_size = float(regime_info.get("pip_size", 0.0001))
  if spot_price <= 0 or atr_1h <= 0:
    record_telemetry_event(
        memory, "EXECUTION", "SKIPPED", pair=pair, reason="invalid_spot_or_atr"
    )
    return {"status": "SKIPPED", "reason": "invalid_spot_or_atr", "pair": pair}

  stop_distance = max(atr_1h * cfg.stop_atr_mult, pip_size * 8.0)
  stop_pips = stop_distance / pip_size
  if stop_pips > 0 and (spread_pips / stop_pips) > cfg.max_spread_to_stop_ratio:
    reason = f"spread_ratio_too_high({round(spread_pips / stop_pips, 2)})"
    record_telemetry_event(
        memory, "EXECUTION", "SKIPPED", pair=pair, reason=reason
    )
    return {"status": "SKIPPED", "reason": reason, "pair": pair}

  conviction_mult = max(0.5, min(1.25, 0.5 + abs(consensus["score"])))
  desired_risk_usd = (
      memory.portfolio.equity_usd * cfg.base_risk_pct * conviction_mult
  )
  risk_budget_usd = min(desired_risk_usd, remaining_risk_budget)

  usd_per_unit = compute_usd_per_price_unit(pair, spot_price)
  units = risk_budget_usd / (stop_distance * max(usd_per_unit, 1e-8))
  units = max(100.0, round(units, 2))

  margin_needed = (units * spot_price * usd_per_unit) / max(
      cfg.leverage_factor, 1.0
  )
  if margin_needed > memory.portfolio.margin_available_usd:
    reason = "insufficient_margin_available"
    record_telemetry_event(
        memory, "EXECUTION", "SKIPPED", pair=pair, reason=reason
    )
    return {"status": "SKIPPED", "reason": reason, "pair": pair}

  side = consensus["action"]
  tp_distance = stop_distance * (
      cfg.tp_atr_mult / max(cfg.stop_atr_mult, 1e-6)
  )
  entry_price = spot_price + (
      spread_pips * pip_size if side == "BUY" else -spread_pips * pip_size
  )
  stop_loss = (
      entry_price - stop_distance if side == "BUY" else entry_price + stop_distance
  )
  take_profit = (
      entry_price + tp_distance if side == "BUY" else entry_price - tp_distance
  )

  pos = Position(
      position_id=f"pos_{int(time.time() * 1000)}_{pair}",
      pair=pair,
      side=side,
      initial_units=units,
      remaining_units=units,
      entry_price=round(entry_price, 6),
      stop_loss=round(stop_loss, 6),
      take_profit=round(take_profit, 6),
      atr_at_entry=atr_1h,
      regime_at_entry=str(regime_info.get("regime", "RANGING")),
      risk_budget_usd=round(risk_budget_usd, 2),
      usd_per_price_unit=usd_per_unit,
      spread_pips_at_entry=spread_pips,
      active_rule_ids=consensus.get("rule_ids", []),
      agent_attribution={"consensus": consensus, "proposals": proposals},
  )

  memory.portfolio.positions.append(asdict(pos))
  memory.portfolio.margin_used_usd = round(
      memory.portfolio.margin_used_usd + margin_needed, 2
  )
  memory.portfolio.margin_available_usd = round(
      max(0.0, memory.portfolio.equity_usd - memory.portfolio.margin_used_usd),
      2,
  )
  memory.portfolio.trade_history.append({
      "position_id": pos.position_id,
      "pair": pair,
      "side": side,
      "units": units,
      "entry_price": pos.entry_price,
      "stop_loss": pos.stop_loss,
      "take_profit": pos.take_profit,
      "risk_budget_usd": pos.risk_budget_usd,
      "status": "OPEN",
      "opened_at": pos.opened_at,
  })
  record_telemetry_event(memory, "EXECUTION", "OPENED", pair=pair, reason=side)
  memory.save(store, stage="TRADE_OPENED")
  return {"status": "OPENED", "position": asdict(pos), "consensus": consensus}


# ==============================================================================
# 7. PROFESSOR LEARNING LOOP, 60s SL/TP MONITOR & GRACEFUL SHUTDOWN
# ==============================================================================
def run_professor_learning_step(
    rotator: GeminiKeyRotator,
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
) -> Dict[str, Any]:
  recent_trades = memory.portfolio.trade_history[-15:]
  recent_tel = memory.module_telemetry.get("funnel_counts", {})
  prompt = (
      "You are the Professor review agent for a multi-agent FX bot.\n"
      f"Current agent weights: {json.dumps(memory.agent_weights)}\n"
      f"Funnel counts: {json.dumps(recent_tel)}\n"
      f"Recent trades: {json.dumps(recent_trades)}\n"
      "Return ONLY a JSON object with:\n"
      '  "weight_deltas": {"AnalystAgent": float, "RiskManagerAgent": float, "PortfolioManagerAgent": float},\n'
      '  "new_rules": [{"id": "R_...", "regime": "TRENDING_BULL|TRENDING_BEAR|RANGING|HIGH_VOL|ALL", "rule": "short rule"}]\n'
      "Keep each weight delta between -0.05 and +0.05 and return at most 2 concise rules."
  )
  raw = generate_with_fallback(
      rotator,
      prompt=prompt,
      system_instruction="Output valid JSON only. Be concise and empirical.",
      temperature=0.2,
      response_json=True,
  )
  parsed = parse_json_safe(raw, {"weight_deltas": {}, "new_rules": []})

  deltas = parsed.get("weight_deltas") or {}
  for agent_name in list(memory.agent_weights.keys()):
    raw_delta = float(deltas.get(agent_name, 0.0) or 0.0)
    clamped_delta = max(-0.05, min(0.05, raw_delta))
    updated_w = max(
        0.5, min(1.5, round(memory.agent_weights[agent_name] + clamped_delta, 3))
    )
    memory.agent_weights[agent_name] = updated_w

  new_rules = parsed.get("new_rules") or []
  for idx, item in enumerate(new_rules[:2]):
    if not isinstance(item, dict):
      continue
    rule_text = str(item.get("rule", "")).strip()
    if not rule_text:
      continue
    rule_id = str(item.get("id") or f"R_{int(time.time())}_{idx}")
    regime_tag = str(item.get("regime") or "ALL").upper()
    memory.rule_ledger[rule_id] = {
        "rule": rule_text,
        "regime": regime_tag,
        "active": True,
        "updated_at": utc_now(),
    }
    formatted = f"[{rule_id}][{regime_tag}] {rule_text}"
    if formatted not in memory.learned_rules:
      memory.learned_rules.append(formatted)

  memory.learned_rules = memory.learned_rules[-12:]
  memory.save(store, stage="PROFESSOR_UPDATED")
  return {
      "agent_weights": dict(memory.agent_weights),
      "learned_rules_count": len(memory.learned_rules),
  }


def fast_monitor_tick(
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    latest_prices: Dict[str, float],
) -> Dict[str, Any]:
  memory.portfolio.ensure_current_session()
  remaining_positions: List[Dict[str, Any]] = []
  closed_now: List[Dict[str, Any]] = []
  unrealized_pnl = 0.0
  reclaimed_margin = 0.0

  for pos in memory.portfolio.positions:
    pair = str(pos.get("pair", ""))
    price = float(latest_prices.get(pair, pos.get("entry_price", 0.0)))
    side = str(pos.get("side", "BUY")).upper()
    units = float(pos.get("remaining_units", pos.get("initial_units", 0.0)))
    entry = float(pos.get("entry_price", price))
    sl = float(pos.get("stop_loss", 0.0))
    tp = float(pos.get("take_profit", 0.0))
    usd_per_unit = float(pos.get("usd_per_price_unit", 1.0))

    exit_reason: Optional[str] = None
    exit_price = price
    if side == "BUY":
      if sl > 0 and price <= sl:
        exit_reason, exit_price = "STOP_LOSS", sl
      elif tp > 0 and price >= tp:
        exit_reason, exit_price = "TAKE_PROFIT", tp
      pnl = (price - entry) * units * usd_per_unit
    else:
      if sl > 0 and price >= sl:
        exit_reason, exit_price = "STOP_LOSS", sl
      elif tp > 0 and price <= tp:
        exit_reason, exit_price = "TAKE_PROFIT", tp
      pnl = (entry - price) * units * usd_per_unit

    if exit_reason is not None:
      realized = (
          (exit_price - entry) * units * usd_per_unit
          if side == "BUY"
          else (entry - exit_price) * units * usd_per_unit
      )
      memory.portfolio.cash_usd = round(memory.portfolio.cash_usd + realized, 2)
      memory.portfolio.daily_realized_pnl = round(
          memory.portfolio.daily_realized_pnl + realized, 2
      )
      reclaimed_margin += float(pos.get("risk_budget_usd", 0.0)) * 5.0
      closed_now.append({
          "position_id": pos.get("position_id"),
          "pair": pair,
          "side": side,
          "exit_price": exit_price,
          "realized_pnl": round(realized, 2),
          "exit_reason": exit_reason,
          "status": "CLOSED",
          "closed_at": utc_now(),
      })
    else:
      unrealized_pnl += pnl
      remaining_positions.append(pos)

  if closed_now:
    memory.portfolio.positions = remaining_positions
    memory.portfolio.trade_history.extend(closed_now)
    memory.portfolio.margin_used_usd = round(
        max(0.0, memory.portfolio.margin_used_usd - reclaimed_margin), 2
    )

  memory.portfolio.equity_usd = round(
      memory.portfolio.cash_usd + unrealized_pnl, 2
  )
  memory.portfolio.peak_equity_usd = max(
      memory.portfolio.peak_equity_usd, memory.portfolio.equity_usd
  )
  memory.portfolio.margin_available_usd = round(
      max(0.0, memory.portfolio.equity_usd - memory.portfolio.margin_used_usd),
      2,
  )
  store.publish_heartbeat(
      liveness=True,
      readiness=True,
      cycle_stage="FAST_MONITOR",
      open_positions_count=len(remaining_positions),
  )
  if closed_now:
    memory.save(store, stage="SL_TP_EXIT")

  return {
      "open_positions": len(remaining_positions),
      "closed_count": len(closed_now),
      "unrealized_pnl": round(unrealized_pnl, 2),
      "equity_usd": memory.portfolio.equity_usd,
  }


def install_graceful_shutdown_handlers(
    on_shutdown: Optional[Callable[[], None]] = None,
) -> None:
  def _handle_sig(signum: int, _frame: Any) -> None:
    print(f"[Shutdown] Received signal {signum}; stopping cleanly...", flush=True)
    SHUTDOWN_EVENT.set()
    if on_shutdown is not None:
      try:
        on_shutdown()
      except Exception:
        pass

  signal.signal(signal.SIGTERM, _handle_sig)
  signal.signal(signal.SIGINT, _handle_sig)


# ==============================================================================
# 8. DEFAULT RUNNER LOOP (WIRE YOUR LIVE PRICE FEED & AGENT PROPOSALS HERE)
# ==============================================================================
def build_regime_proposals(regime_info: Dict[str, Any]) -> List[Dict[str, Any]]:
  """Derives baseline agent proposals from regime bias when no external LLM debate is wired."""
  regime = str(regime_info.get("regime", "RANGING"))
  bias_1h = str(regime_info.get("bias_1h", "NEUTRAL"))
  if regime == "TRENDING_BULL" or bias_1h == "BULLISH":
    return [
        {
            "agent": "AnalystAgent",
            "action": "BUY",
            "confidence": 0.55,
            "rule_ids": ["R_TREND_BULL"],
        },
        {
            "agent": "RiskManagerAgent",
            "action": "BUY",
            "confidence": 0.45,
            "rule_ids": ["R_TREND_BULL"],
        },
        {
            "agent": "PortfolioManagerAgent",
            "action": "BUY",
            "confidence": 0.50,
            "rule_ids": ["R_TREND_BULL"],
        },
    ]
  if regime == "TRENDING_BEAR" or bias_1h == "BEARISH":
    return [
        {
            "agent": "AnalystAgent",
            "action": "SELL",
            "confidence": 0.55,
            "rule_ids": ["R_TREND_BEAR"],
        },
        {
            "agent": "RiskManagerAgent",
            "action": "SELL",
            "confidence": 0.45,
            "rule_ids": ["R_TREND_BEAR"],
        },
        {
            "agent": "PortfolioManagerAgent",
            "action": "SELL",
            "confidence": 0.50,
            "rule_ids": ["R_TREND_BEAR"],
        },
    ]
  return [
      {
          "agent": "AnalystAgent",
          "action": "HOLD",
          "confidence": 0.25,
          "rule_ids": [],
      },
      {
          "agent": "RiskManagerAgent",
          "action": "HOLD",
          "confidence": 0.25,
          "rule_ids": [],
      },
      {
          "agent": "PortfolioManagerAgent",
          "action": "HOLD",
          "confidence": 0.25,
          "rule_ids": [],
      },
  ]


def run_agent_loop(
    pairs: Optional[List[str]] = None,
    enable_professor_llm: bool = False,
) -> None:
  watchlist = pairs or ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
  store = DecentralizedStateStore(namespace="live", fallback_file=MEMORY_FILE)
  memory = EcosystemMemory.load(store)
  classifier = RegimeClassificationModule()
  cfg = TradeExecutionConfig()
  rotator: Optional[GeminiKeyRotator] = None

  if enable_professor_llm:
    rotator = get_gemini_rotator()

  install_graceful_shutdown_handlers(
      lambda: (
          memory.save(store, stage="SHUTDOWN"),
          store.close_connections(),
      )
  )

  last_debate_ts = 0.0
  last_fast_ts = 0.0

  print(
      f"[{BUILD_TAG}] Starting loop for pairs={watchlist} "
      f"(fast={FAST_MONITOR_INTERVAL_SEC}s, debate={FULL_DEBATE_INTERVAL_SEC}s).",
      flush=True,
  )

  while not SHUTDOWN_EVENT.is_set():
    now_mono = time.monotonic()
    latest_prices: Dict[str, float] = {}

    if now_mono - last_fast_ts >= FAST_MONITOR_INTERVAL_SEC:
      last_fast_ts = now_mono
      for pos in memory.portfolio.positions:
        p_name = str(pos.get("pair", ""))
        if p_name:
          latest_prices[p_name] = float(pos.get("entry_price", 0.0))
      fast_monitor_tick(memory, store, latest_prices)

    if now_mono - last_debate_ts >= FULL_DEBATE_INTERVAL_SEC:
      last_debate_ts = now_mono
      for pair in watchlist:
        if SHUTDOWN_EVENT.is_set():
          break
        # Replace df_1h/df_4h/df_15m below with your live market-data DataFrames
        regime_info = classifier.classify_multi_timeframe(
            pair=pair, df_1h=None, df_4h=None, df_15m=None
        )
        proposals = build_regime_proposals(regime_info)
        outcome = execute_if_approved(
            memory=memory,
            store=store,
            regime_info=regime_info,
            proposals=proposals,
            spread_pips=1.2,
            cfg=cfg,
        )
        print(
            f"[Cycle] {pair} -> {outcome.get('status')} ({outcome.get('reason', '')})",
            flush=True,
        )

      if enable_professor_llm and rotator is not None:
        try:
          run_professor_learning_step(rotator, memory, store)
        except Exception as exc:
          print(f"[Professor Warning] {exc}", flush=True)

      memory.save(store, stage="CYCLE_COMPLETE")

    _interruptible_sleep(5.0)


if __name__ == "__main__":
  run_agent_loop(enable_professor_llm=False)
