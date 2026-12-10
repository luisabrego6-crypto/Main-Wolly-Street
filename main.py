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
from google.oauth2 import service_account
import pandas as pd
import requests

BUILD_TAG: Final[str] = "MAIN-WOLLY-STREET-V14-VERTEX-SHUTDOWN-FIX"
FAST_MONITOR_INTERVAL_SEC: Final[int] = 60
FULL_DEBATE_INTERVAL_SEC: Final[int] = 900
SHUTDOWN_EVENT = threading.Event()


# ==============================================================================
# 1. VERTEX AI CLIENT POOL & GEMINI 4 MODEL CONFIGURATION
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

VERTEX_SCOPES: Final[List[str]] = [
    "https://www.googleapis.com/auth/cloud-platform",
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


def _interruptible_sleep(seconds: float) -> None:
  deadline = time.monotonic() + max(0.0, seconds)
  while not SHUTDOWN_EVENT.is_set():
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      break
    SHUTDOWN_EVENT.wait(timeout=min(1.0, remaining))


def _load_vertex_credentials_and_project() -> Tuple[service_account.Credentials, str]:
  """Loads service account credentials and GCP project ID from Railway GOOGLE JSON."""
  raw_json = _clean_secret(
      os.environ.get("GOOGLE")
      or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS_JSON")
  )

  if raw_json:
    try:
      info = json.loads(raw_json)
    except json.JSONDecodeError as exc:
      raise RuntimeError(
          f"Invalid JSON in GOOGLE environment variable: {exc}"
      ) from exc

    if not isinstance(info, dict) or not info.get("client_email"):
      raise RuntimeError(
          "GOOGLE environment variable does not contain a valid service account JSON object."
      )

    creds = service_account.Credentials.from_service_account_info(
        info, scopes=VERTEX_SCOPES
    )
    project_id = (
        _clean_secret(os.environ.get("GOOGLE_CLOUD_PROJECT"))
        or _clean_secret(os.environ.get("VERTEX_PROJECT"))
        or str(info.get("project_id", "")).strip()
    )
    if not project_id:
      raise RuntimeError(
          "Missing Google Cloud project ID in GOOGLE JSON and GOOGLE_CLOUD_PROJECT."
      )
    return creds, project_id

  creds_path = _clean_secret(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))
  if creds_path and os.path.exists(creds_path):
    creds = service_account.Credentials.from_service_account_file(
        creds_path, scopes=VERTEX_SCOPES
    )
    with open(creds_path, "r", encoding="utf-8") as f:
      info = json.load(f)
    project_id = (
        _clean_secret(os.environ.get("GOOGLE_CLOUD_PROJECT"))
        or _clean_secret(os.environ.get("VERTEX_PROJECT"))
        or str(info.get("project_id", "")).strip()
    )
    if not project_id:
      raise RuntimeError(
          "Missing Google Cloud project ID in credential file and GOOGLE_CLOUD_PROJECT."
      )
    return creds, project_id

  visible_vars = sorted(
      [k for k in os.environ.keys() if not k.startswith("RAILWAY_")]
  )
  raise RuntimeError(
      "Missing Vertex AI service account credentials. Set GOOGLE (service account JSON)"
      f" in Railway Variables. Visible non-system variables: {visible_vars}"
  )


class VertexAIClientPool:
  """Initializes GenAI Vertex AI client using service account credentials from env."""

  def __init__(self) -> None:
    self.credentials, self.project_id = _load_vertex_credentials_and_project()
    self.location = (
        _clean_secret(os.environ.get("GOOGLE_CLOUD_LOCATION"))
        or _clean_secret(os.environ.get("VERTEX_LOCATION"))
        or "us-central1"
    )
    self.client = genai.Client(
        vertexai=True,
        project=self.project_id,
        location=self.location,
        credentials=self.credentials,
    )
    self._call_index: int = 0
    print(
        f"[Auth] Initialized Vertex AI client | project={self.project_id}"
        f" | location={self.location} | sa={self.credentials.service_account_email}",
        flush=True,
    )

  def next_client(self) -> Tuple[str, genai.Client]:
    self._call_index += 1
    return f"vertex:{self.project_id}:{self.location}", self.client


def get_gemini_rotator() -> VertexAIClientPool:
  return VertexAIClientPool()


def _get_active_model_list(rotator: VertexAIClientPool) -> List[str]:
  """Verifies active Gemini 4 models on Vertex AI while keeping strict Gemini 4 allowlist."""
  global _DISCOVERED_MODELS
  if _DISCOVERED_MODELS is not None:
    return _DISCOVERED_MODELS

  available_on_api = set()
  try:
    for m in rotator.client.models.list():
      name = getattr(m, "name", "") or ""
      short_name = name.split("/")[-1].strip()
      actions = getattr(m, "supported_actions", []) or []
      if short_name in ALLOWED_GEMINI_4_MODELS and (
          not actions or "generateContent" in actions
      ):
        available_on_api.add(short_name)
  except Exception as exc:
    print(f"[Model Discovery Note] {exc}", flush=True)

  if available_on_api:
    active = [m for m in MODEL_CANDIDATES if m in available_on_api]
  else:
    active = list(MODEL_CANDIDATES)

  _DISCOVERED_MODELS = active
  print(f"[Models Active - Vertex AI] {active}", flush=True)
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
    rotator: VertexAIClientPool,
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
    label, client = rotator.next_client()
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
      if SHUTDOWN_EVENT.is_set():
        raise RuntimeError("Shutdown requested during model generation.") from exc
      if _is_rate_or_transient_error(exc):
        print(
            f"[Vertex Quota/Retry] {label} hit 429/503 on {model_name} — backing off briefly...",
            flush=True,
        )
        _interruptible_sleep(1.5)
        continue
      if (
          "404" in err_str
          or "NOT_FOUND" in err_str.upper()
          or "PERMISSION_DENIED" in err_str.upper()
          or "403" in err_str
      ):
        print(
            f"[Model Skip] {model_name} unavailable in {label} ({exc}) — stepping to next Gemini 4 model...",
            flush=True,
        )
        continue
      print(
          f"[Fallback warning] {label} / {model_name} failed: {exc}",
          flush=True,
      )
      continue

  raise RuntimeError(
      f"All Vertex AI model attempts failed. Last error: {last_error}"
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
# 5. MULTI-TIMEFRAME TECHNICAL FEATURES, SESSION GUARD & FAT-TAILED MONTE CARLO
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
    pip_size = 0.01 if "JPY" in pair else 0.0001
    if df_1h is None or df_1h.empty or len(df_1h) < 20:
      return {
          "regime": "RANGING",
          "strategy_mode": "MEAN_REVERSION",
          "atr": round(15 * pip_size, 5),
          "atr_pips": 15.0,
          "trend_strength": 0.0,
          "volatility_ratio": 1.0,
          "rsi_1h": 50.0,
          "rsi_15m": 50.0,
          "bias_4h": "NEUTRAL",
          "bias_1h": "NEUTRAL",
          "bias_15m": "NEUTRAL",
          "mtf_aligned": False,
      }

    closes = df_1h["Close"].astype(float)
    highs = df_1h["High"].astype(float)
    lows = df_1h["Low"].astype(float)

    prev_close = closes.shift(1)
    tr = pd.concat(
        [
            highs - lows,
            (highs - prev_close).abs(),
            (lows - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_14 = float(tr.rolling(14).mean().iloc[-1])
    atr_50 = float(tr.rolling(min(50, len(tr))).mean().iloc[-1])
    if math.isnan(atr_14) or atr_14 <= 0:
      atr_14 = 15 * pip_size
    if math.isnan(atr_50) or atr_50 <= 0:
      atr_50 = atr_14

    vol_ratio = atr_14 / atr_50
    ema_fast = float(closes.ewm(span=9, adjust=False).mean().iloc[-1])
    ema_slow = float(closes.ewm(span=21, adjust=False).mean().iloc[-1])
    trend_spread_atr = abs(ema_fast - ema_slow) / max(atr_14, 1e-8)

    if vol_ratio >= 1.65:
      regime = "HIGH_VOL_BREAKDOWN"
      strategy_mode = "BREAKOUT_DEFENSIVE"
    elif trend_spread_atr >= 0.75:
      regime = "TRENDING"
      strategy_mode = "TREND_FOLLOWING"
    else:
      regime = "RANGING"
      strategy_mode = "MEAN_REVERSION"

    bias_1h = self._trend_bias(df_1h)
    bias_4h = self._trend_bias(df_4h) if df_4h is not None else bias_1h
    bias_15m = self._trend_bias(df_15m) if df_15m is not None else bias_1h
    rsi_1h = self._compute_rsi(closes, 14)
    rsi_15m = (
        self._compute_rsi(df_15m["Close"].astype(float), 14)
        if df_15m is not None and not df_15m.empty
        else rsi_1h
    )
    mtf_aligned = bias_4h == bias_1h and bias_4h != "NEUTRAL"

    return {
        "regime": regime,
        "strategy_mode": strategy_mode,
        "atr": round(atr_14, 5),
        "atr_pips": round(atr_14 / pip_size, 2),
        "trend_strength": round(trend_spread_atr, 3),
        "volatility_ratio": round(vol_ratio, 3),
        "rsi_1h": rsi_1h,
        "rsi_15m": rsi_15m,
        "bias_4h": bias_4h,
        "bias_1h": bias_1h,
        "bias_15m": bias_15m,
        "mtf_aligned": mtf_aligned,
    }


class ExogenousNewsSentimentEngine:
  """Parses real-time news to detect macro shocks and pause execution ahead of high-impact events."""

  SHOCK_KEYWORDS: Final[Tuple[str, ...]] = (
      "emergency rate",
      "surprise hike",
      "surprise cut",
      "flash crash",
      "currency intervention",
      "central bank intervention",
      "default",
      "war declared",
      "banking crisis",
      "trading halted",
  )

  def __init__(self, rotator: VertexAIClientPool) -> None:
    self.rotator = rotator

  def evaluate_shock_filter(
      self, headlines: List[Dict[str, str]]
  ) -> Dict[str, Any]:
    titles = [h.get("title", "") for h in headlines[:25]]
    joined_lower = " | ".join(titles).lower()

    keyword_hits = [kw for kw in self.SHOCK_KEYWORDS if kw in joined_lower]
    if keyword_hits:
      return {
          "pause_execution": True,
          "risk_level": "EXTREME",
          "sentiment_score": -0.9,
          "reason": f"Immediate shock keyword trigger: {keyword_hits[0]}",
      }

    prompt = f"""
Analyze these live institutional FX/macro headlines for imminent high-impact volatility shocks
(e.g., unscheduled central bank decisions, geopolitical escalation, liquidity crises).
Headlines: {json.dumps(titles[:15])}

Return ONLY valid JSON:
- "pause_execution": boolean (true ONLY if an acute macro shock is unfolding right now)
- "risk_level": "LOW" | "MODERATE" | "HIGH" | "EXTREME"
- "sentiment_score": number from -1.0 (risk-off panic) to 1.0 (risk-on calm)
- "reason": concise 1-sentence summary
"""
    raw = generate_with_fallback(
        rotator=self.rotator,
        prompt=prompt,
        system_instruction="Output strictly valid JSON.",
        temperature=0.1,
        response_json=True,
    )
    fallback = {
        "pause_execution": False,
        "risk_level": "LOW",
        "sentiment_score": 0.0,
        "reason": "Normal macro news flow.",
    }
    res = parse_json_safe(raw, fallback)
    res["pause_execution"] = bool(res.get("pause_execution", False))
    return res


class MonteCarloSimulator:
  """Runs unseeded fat-tailed Student-t price-path simulations to cap tail drawdown risk."""

  def __init__(self, num_paths: int = 350, horizon_bars: int = 16) -> None:
    self.num_paths = num_paths
    self.horizon_bars = horizon_bars

  def _student_t_shock(
      self, rng: random.Random, sigma: float, df: float = 4.0
  ) -> float:
    """Generates fat-tailed Student-t return shock normalized to target standard deviation."""
    z = rng.gauss(0.0, 1.0)
    chi2 = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(int(df)))
    t_val = z / math.sqrt(max(chi2 / df, 1e-6))
    norm_factor = math.sqrt((df - 2.0) / df) if df > 2.0 else 1.0
    return t_val * norm_factor * sigma

  def simulate_sizing_multiplier(
      self,
      spot_price: float,
      atr: float,
      side: str,
      stop_distance: float,
      take_profit_distance: float,
      max_tail_loss_prob: float = 0.62,
  ) -> Dict[str, Any]:
    rng = random.SystemRandom()
    sigma = max(atr / max(spot_price, 1e-6), 0.0005)
    stop_hits = 0
    tp_hits = 0
    terminal_returns: List[float] = []

    for _ in range(self.num_paths):
      price = spot_price
      hit_outcome = "OPEN"
      for _ in range(self.horizon_bars):
        shock = self._student_t_shock(rng, sigma, df=4.0)
        price = price * (1.0 + shock)
        move = (price - spot_price) if side == "LONG" else (spot_price - price)
        if move <= -stop_distance:
          hit_outcome = "SL"
          break
        if move >= take_profit_distance:
          hit_outcome = "TP"
          break

      if hit_outcome == "SL":
        stop_hits += 1
        terminal_returns.append(-stop_distance / spot_price)
      elif hit_outcome == "TP":
        tp_hits += 1
        terminal_returns.append(take_profit_distance / spot_price)
      else:
        move = (price - spot_price) if side == "LONG" else (spot_price - price)
        terminal_returns.append(move / spot_price)

    stop_prob = stop_hits / self.num_paths
    tp_prob = tp_hits / self.num_paths
    sorted_rets = sorted(terminal_returns)
    var_95 = sorted_rets[max(0, int(0.05 * self.num_paths) - 1)]

    if stop_prob > max_tail_loss_prob:
      size_multiplier = 0.0
    elif stop_prob > 0.50:
      size_multiplier = 0.5
    elif tp_prob >= 0.45 and stop_prob < 0.40:
      size_multiplier = 1.15
    else:
      size_multiplier = 1.0

    return {
        "stop_hit_prob": round(stop_prob, 3),
        "tp_hit_prob": round(tp_prob, 3),
        "var_95_pct": round(var_95 * 100, 3),
        "size_multiplier": size_multiplier,
    }


# ==============================================================================
# 6. ALPHA ATTRIBUTION ENGINE & RULE-PRUNING PROFESSOR AGENT
# ==============================================================================
class AlphaAttributionEngine:
  """Tags trades with votes, updates regime & rule ledgers, and calibrates weights."""

  def __init__(self, memory: EcosystemMemory) -> None:
    self.memory = memory

  def record_closed_trade(
      self,
      position: Dict[str, Any],
      exit_price: float,
      exit_reason: str,
      total_trade_pnl: float,
  ) -> None:
    attribution = position.get("agent_attribution", {})
    regime = str(position.get("regime_at_entry", "UNKNOWN"))

    r_stat = self.memory.regime_stats.setdefault(
        regime,
        {"trades": 0, "wins": 0, "losses": 0, "total_pnl": 0.0, "pnls": []},
    )
    r_stat["trades"] = int(r_stat.get("trades", 0)) + 1
    if total_trade_pnl > 0:
      r_stat["wins"] = int(r_stat.get("wins", 0)) + 1
    elif total_trade_pnl < 0:
      r_stat["losses"] = int(r_stat.get("losses", 0)) + 1
    r_stat["total_pnl"] = round(
        float(r_stat.get("total_pnl", 0.0)) + total_trade_pnl, 2
    )
    pnls_list = list(r_stat.get("pnls", []))
    pnls_list.append(round(total_trade_pnl, 2))
    r_stat["pnls"] = pnls_list[-50:]

    for rule_text in position.get("active_rule_ids", []):
      rl = self.memory.rule_ledger.setdefault(
          rule_text, {"trades": 0, "wins": 0, "total_pnl": 0.0}
      )
      rl["trades"] = int(rl.get("trades", 0)) + 1
      if total_trade_pnl > 0:
        rl["wins"] = int(rl.get("wins", 0)) + 1
      rl["total_pnl"] = round(
          float(rl.get("total_pnl", 0.0)) + total_trade_pnl, 2
      )

    record = {
        "timestamp": utc_now(),
        "position_id": position.get("position_id"),
        "pair": position.get("pair"),
        "side": position.get("side"),
        "regime": regime,
        "realized_pnl": round(total_trade_pnl, 2),
        "exit_reason": exit_reason,
        "votes": attribution,
    }
    self.memory.attribution_ledger.append(record)

    if total_trade_pnl < 0:
      self.memory.error_repository.append({
          "timestamp": utc_now(),
          "pair": position.get("pair"),
          "side": position.get("side"),
          "regime": regime,
          "pnl": round(total_trade_pnl, 2),
          "reason": exit_reason,
          "analyst_thesis": attribution.get("AnalystAgent", {}).get("detail", ""),
      })

    lr = 0.03
    if total_trade_pnl > 0:
      outcome_sign = 1.0
    elif total_trade_pnl < 0:
      outcome_sign = -1.0
    else:
      outcome_sign = 0.0

    for agent_name in ("AnalystAgent", "RiskManagerAgent", "PortfolioManagerAgent"):
      vote = attribution.get(agent_name, {}).get("vote", "ABSTAIN")
      current_w = self.memory.agent_weights.get(agent_name, 1.0)
      if vote == "APPROVE" and outcome_sign != 0.0:
        updated_w = current_w + (lr * outcome_sign)
      elif vote == "REJECT" and outcome_sign < 0.0:
        updated_w = current_w + (lr * 0.5)
      else:
        updated_w = current_w
      self.memory.agent_weights[agent_name] = round(
          min(max(updated_w, 0.5), 1.75), 4
      )


class ProfessorAgent:
  """Offline EOD mentor that prunes underperforming rules, normalizes weights, and refines policy."""

  def __init__(self, rotator: VertexAIClientPool, memory: EcosystemMemory) -> None:
    self.rotator = rotator
    self.memory = memory

  def _prune_negative_rules_and_decay_weights(self) -> List[str]:
    pruned: List[str] = []
    surviving_rules: List[str] = []
    for rule in self.memory.learned_rules:
      stats = self.memory.rule_ledger.get(rule, {})
      trades = int(stats.get("trades", 0))
      total_pnl = float(stats.get("total_pnl", 0.0))
      if trades >= 8 and total_pnl < 0.0:
        pruned.append(rule)
        self.memory.rule_ledger.pop(rule, None)
      else:
        surviving_rules.append(rule)
    self.memory.learned_rules = surviving_rules

    for agent_name, w in list(self.memory.agent_weights.items()):
      decayed = 1.0 + ((w - 1.0) * 0.98)
      self.memory.agent_weights[agent_name] = round(decayed, 4)

    return pruned

  def run_eod_evaluation(self) -> Dict[str, Any]:
    today_str = current_fx_session_date()
    if self.memory.portfolio.last_eod_date == today_str:
      return {"status": "ALREADY_RAN_TODAY"}

    pruned_rules = self._prune_negative_rules_and_decay_weights()
    metrics = RiskAdjustedMetricsEngine.compute_metrics(self.memory)
    recent_trades = self.memory.portfolio.trade_history[-20:]
    recent_debates = self.memory.debate_logs[-10:]
    recent_errors = self.memory.error_repository[-10:]
    prompt = f"""
You are The Professor, the offline EOD quantitative mentor for Main-Wolly-Street.
Review today's risk-adjusted performance, regime edge ledger, rule performance, and debate logs:
- Risk-Adjusted Metrics: {json.dumps(metrics)}
- Regime Performance Ledger: {json.dumps(self.memory.regime_stats)}
- Active Rule Performance Ledger: {json.dumps(self.memory.rule_ledger)}
- Pruned Underperforming Rules Today: {json.dumps(pruned_rules)}
- Agent Weights: {json.dumps(self.memory.agent_weights)}
- Recent Trades: {json.dumps(recent_trades)}
- Recent Losses (Error Repository): {json.dumps(recent_errors)}
- Recent Debates: {json.dumps(recent_debates)}
- Existing Rules: {json.dumps(self.memory.learned_rules)}

BOUNDARY RULE: Generate strategy refinements ONLY for entry timing, multi-timeframe
alignment, and statistical edge quality. Never propose rules that alter max risk per
trade (1.0%), daily loss limits (2.0%), or max drawdown limits (8.0%).

Return ONLY valid JSON:
- "new_learned_rule": string (1 concrete entry/regime rule to append, or "" if none needed)
- "analyst_prompt_addon": concise 1-sentence strategy refinement for the AnalystAgent
- "eod_summary": concise performance, Sharpe/Sortino & regime review
"""
    raw = generate_with_fallback(
        rotator=self.rotator,
        prompt=prompt,
        system_instruction="Be rigorous, statistical, and output valid JSON.",
        temperature=0.2,
        response_json=True,
    )
    review = parse_json_safe(
        raw,
        {
            "new_learned_rule": "",
            "analyst_prompt_addon": "Enter only when 4H and 1H trends align with positive regime expectancy.",
            "eod_summary": "EOD quantitative audit completed.",
        },
    )

    new_rule = str(review.get("new_learned_rule", "")).strip()
    if new_rule and new_rule not in self.memory.learned_rules:
      self.memory.learned_rules.append(new_rule)
      self.memory.rule_ledger[new_rule] = {
          "trades": 0,
          "wins": 0,
          "total_pnl": 0.0,
      }

    addon = str(review.get("analyst_prompt_addon", "")).strip()
    if addon:
      self.memory.prompt_refinements["AnalystAgent"] = addon

    self.memory.portfolio.last_eod_date = today_str
    print(
        f"[Professor EOD Audit] Pruned={len(pruned_rules)} |"
        f" {review.get('eod_summary')}",
        flush=True,
    )
    return review


# ==============================================================================
# 7. LIVE BROKER CONNECTOR (OANDA V20 PRICING, CANDLES, SYNC & EXECUTION)
# ==============================================================================
class LiveBrokerConnector:
  """OANDA v20 REST live pricing, candles, ledger sync & idempotent order execution."""

  def __init__(
      self,
      api_key: str,
      account_id: str,
      base_url: str = "[https://api-fxpractice.oanda.com](https://api-fxpractice.oanda.com)",
  ) -> None:
    self.api_key = api_key
    self.account_id = account_id
    self.base_url = base_url.rstrip("/")
    self.session = requests.Session()
    self.session.headers.update({
        "Authorization": f"Bearer {self.api_key}",
        "Content-Type": "application/json",
    })
    self.last_order_latency_ms = 0.0
    self.failed_orders_count = 0
    self.slippage_samples_pips: List[float] = []

  def close_session(self) -> None:
    try:
      self.session.close()
    except Exception:
      pass

  def _normalize_instrument(self, pair: str) -> str:
    cleaned = pair.strip().upper().replace("=X", "").replace("/", "_")
    if "_" not in cleaned and len(cleaned) == 6:
      cleaned = f"{cleaned[:3]}_{cleaned[3:]}"
    return cleaned

  def _request_with_retry(
      self, method: str, url: str, retries: int = 3, **kwargs: Any
  ) -> requests.Response:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
      if SHUTDOWN_EVENT.is_set() and method.upper() == "GET":
        raise RuntimeError("Shutdown in progress; skipping non-essential GET.")
      try:
        resp = self.session.request(method, url, **kwargs)
        if resp.status_code in (429, 500, 502, 503, 504):
          raise requests.HTTPError(
              f"Transient HTTP {resp.status_code}", response=resp
          )
        resp.raise_for_status()
        return resp
      except Exception as exc:
        last_exc = exc
        if attempt < retries - 1 and not SHUTDOWN_EVENT.is_set():
          _interruptible_sleep(0.5 * (2**attempt))
          continue
        raise last_exc
    raise RuntimeError(f"Request failed after retries: {last_exc}")

  def get_account_summary_and_positions(self) -> Dict[str, Any]:
    summary_url = f"{self.base_url}/v3/accounts/{self.account_id}/summary"
    pos_url = f"{self.base_url}/v3/accounts/{self.account_id}/openPositions"

    s_resp = self._request_with_retry("GET", summary_url, timeout=6)
    acct = s_resp.json().get("account", {})

    p_resp = self._request_with_retry("GET", pos_url, timeout=6)
    raw_positions = p_resp.json().get("positions", [])

    open_map: Dict[str, Dict[str, Any]] = {}
    for pos in raw_positions:
      inst = pos.get("instrument", "")
      long_u = float(pos.get("long", {}).get("units", 0))
      short_u = float(pos.get("short", {}).get("units", 0))
      if long_u > 0:
        open_map[inst] = {
            "side": "LONG",
            "units": long_u,
            "avg_price": float(pos["long"].get("averagePrice", 0.0)),
            "unrealized_pl": float(pos["long"].get("unrealizedPL", 0.0)),
        }
      elif short_u < 0:
        open_map[inst] = {
            "side": "SHORT",
            "units": abs(short_u),
            "avg_price": float(pos["short"].get("averagePrice", 0.0)),
            "unrealized_pl": float(pos["short"].get("unrealizedPL", 0.0)),
        }

    return {
        "balance": float(acct.get("balance", 0.0)),
        "nav": float(acct.get("NAV", 0.0)),
        "unrealized_pl": float(acct.get("unrealizedPL", 0.0)),
        "margin_used": float(acct.get("marginUsed", 0.0)),
        "margin_available": float(acct.get("marginAvailable", 0.0)),
        "financing": float(acct.get("financing", 0.0)),
        "open_positions": open_map,
    }

  def get_candles_df(
      self, pair: str, granularity: str = "H1", count: int = 80
  ) -> Optional[pd.DataFrame]:
    instrument = self._normalize_instrument(pair)
    url = f"{self.base_url}/v3/instruments/{instrument}/candles"
    params = {
        "granularity": granularity,
        "count": count,
        "price": "M",
        "dailyAlignment": 17,
        "alignmentTimezone": "America/New_York",
    }
    resp = self._request_with_retry("GET", url, params=params, timeout=6)
    candles = resp.json().get("candles", [])
    rows = []
    for c in candles:
      if not c.get("complete", True):
        continue
      mid = c.get("mid", {})
      rows.append({
          "Time": c.get("time"),
          "Open": float(mid.get("o", 0.0)),
          "High": float(mid.get("h", 0.0)),
          "Low": float(mid.get("l", 0.0)),
          "Close": float(mid.get("c", 0.0)),
          "Volume": int(c.get("volume", 0)),
      })
    if not rows:
      return None
    return pd.DataFrame(rows)

  def get_live_quotes(self, pairs: List[str]) -> Dict[str, Dict[str, float]]:
    inst_to_pair = {self._normalize_instrument(p): p for p in pairs}
    instruments_csv = ",".join(inst_to_pair.keys())
    endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/pricing"
    resp = self._request_with_retry(
        "GET", endpoint, params={"instruments": instruments_csv}, timeout=6
    )

    quotes: Dict[str, Dict[str, float]] = {}
    for item in resp.json().get("prices", []):
      inst = item.get("instrument")
      pair = inst_to_pair.get(inst)
      if not pair:
        continue
      bids = item.get("bids", [])
      asks = item.get("asks", [])
      if bids and asks:
        bid = float(bids[0]["price"])
        ask = float(asks[0]["price"])
        mid = (bid + ask) / 2.0
        pip_size = 0.01 if "JPY" in pair else 0.0001
        decimals = 3 if "JPY" in pair else 5
        quotes[pair] = {
            "bid": round(bid, decimals),
            "ask": round(ask, decimals),
            "mid": round(mid, decimals),
            "spread_pips": round((ask - bid) / pip_size, 2),
        }
    return quotes

  def execute_order(
      self,
      pair: str,
      side: str,
      units: float,
      client_order_id: str,
      stop_loss: Optional[float] = None,
      take_profit: Optional[float] = None,
  ) -> Dict[str, Any]:
    t0 = time.time()
    instrument = self._normalize_instrument(pair)
    signed_units = int(round(abs(units)))
    if signed_units <= 0:
      raise ValueError("Order units must round to at least 1 unit.")
    if side.upper() in ("SELL", "SHORT"):
      signed_units = -signed_units

    decimals = 3 if "JPY" in instrument else 5
    order_body: Dict[str, Any] = {
        "type": "MARKET",
        "instrument": instrument,
        "units": str(signed_units),
        "timeInForce": "FOK",
        "positionFill": "DEFAULT",
        "clientExtensions": {
            "id": client_order_id[:128],
            "tag": "MAIN_WOLLY_STREET",
        },
    }
    if stop_loss is not None:
      order_body["stopLossOnFill"] = {
          "price": f"{float(stop_loss):.{decimals}f}"
      }
    if take_profit is not None:
      order_body["takeProfitOnFill"] = {
          "price": f"{float(take_profit):.{decimals}f}"
      }

    endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/orders"
    try:
      resp = self._request_with_retry(
          "POST", endpoint, retries=2, json={"order": order_body}, timeout=8
      )
      self.last_order_latency_ms = round((time.time() - t0) * 1000, 1)
      return resp.json()
    except Exception:
      self.failed_orders_count += 1
      raise

  def close_instrument_position(
      self, pair: str, units_to_close: Optional[int] = None
  ) -> Dict[str, Any]:
    instrument = self._normalize_instrument(pair)
    endpoint = (
        f"{self.base_url}/v3/accounts/{self.account_id}/positions/{instrument}/close"
    )
    open_endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/openPositions"
    open_resp = self.session.get(open_endpoint, timeout=6)
    open_resp.raise_for_status()
    close_body: Dict[str, str] = {}
    unit_arg = str(abs(int(units_to_close))) if units_to_close else "ALL"

    for pos in open_resp.json().get("positions", []):
      if pos.get("instrument") == instrument:
        if float(pos.get("long", {}).get("units", 0)) > 0:
          close_body["longUnits"] = unit_arg
        if float(pos.get("short", {}).get("units", 0)) < 0:
          close_body["shortUnits"] = unit_arg
        break

    if not close_body:
      return {"status": "NO_OPEN_POSITION", "instrument": instrument}

    resp = self.session.put(endpoint, json=close_body, timeout=6)
    resp.raise_for_status()
    return resp.json()

  def close_all_positions(self) -> List[Dict[str, Any]]:
    endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/openPositions"
    resp = self.session.get(endpoint, timeout=5)
    resp.raise_for_status()
    results = []
    for pos in resp.json().get("positions", []):
      inst = pos.get("instrument")
      if inst:
        results.append(self.close_instrument_position(inst))
    return results


# ==============================================================================
# 8. BROKER RECONCILIATION, CORRELATION GUARD & CONSENSUS DEBATE AGENTS
# ==============================================================================
def reconcile_with_oanda_ledger(
    memory: EcosystemMemory,
    attribution: AlphaAttributionEngine,
    broker: Optional[LiveBrokerConnector],
    live_prices: Dict[str, float],
    is_shadow: bool = False,
) -> None:
  if is_shadow or broker is None or SHUTDOWN_EVENT.is_set():
    return
  try:
    acct = broker.get_account_summary_and_positions()
    oanda_open = acct.get("open_positions", {})
    still_open: List[Dict[str, Any]] = []

    for pos in memory.portfolio.positions:
      inst = broker._normalize_instrument(pos["pair"])
      if inst not in oanda_open:
        exit_px = float(live_prices.get(pos["pair"], pos["entry_price"]))
        usd_mult = float(
            pos.get(
                "usd_per_price_unit",
                compute_usd_per_price_unit(pos["pair"], exit_px),
            )
        )
        diff = (
            (exit_px - float(pos["entry_price"]))
            if pos["side"] == "LONG"
            else (float(pos["entry_price"]) - exit_px)
        )
        rem_pnl = diff * float(pos["remaining_units"]) * usd_mult
        total_pnl = round(
            float(pos.get("realized_partial_pnl", 0.0)) + rem_pnl, 2
        )
        memory.portfolio.daily_realized_pnl = round(
            memory.portfolio.daily_realized_pnl + rem_pnl, 2
        )
        memory.portfolio.trade_history.append({
            **pos,
            "status": "CLOSED",
            "exit_price": exit_px,
            "exit_reason": "BROKER_SERVER_SL_TP_SYNC",
            "realized_pnl": total_pnl,
            "closed_at": utc_now(),
        })
        attribution.record_closed_trade(
            pos, exit_px, "BROKER_SERVER_SL_TP_SYNC", total_pnl
        )
        print(
            f"[Broker Sync] Reconciled server-closed {pos['pair']} |"
            f" EstPnL=${total_pnl:+.2f}",
            flush=True,
        )
      else:
        still_open.append(pos)

    memory.portfolio.positions = still_open
    if acct.get("balance", 0.0) > 0:
      memory.portfolio.cash_usd = round(float(acct["balance"]), 2)
      memory.portfolio.equity_usd = round(float(acct["nav"]), 2)
      memory.portfolio.margin_used_usd = round(float(acct["margin_used"]), 2)
      memory.portfolio.margin_available_usd = round(
          float(acct["margin_available"]), 2
      )
      memory.portfolio.financing_usd = round(float(acct["financing"]), 2)
      if memory.portfolio.equity_usd > memory.portfolio.peak_equity_usd:
        memory.portfolio.peak_equity_usd = memory.portfolio.equity_usd
  except Exception as exc:
    print(f"[Broker Sync Warning] {exc}", flush=True)


class ResearcherAgent:
  """Gathers OANDA live quotes, native OANDA 15M/1H/4H candles, and macro news."""

  def __init__(
      self,
      regime_engine: RegimeClassificationModule,
      sentiment_engine: ExogenousNewsSentimentEngine,
      broker: Optional[LiveBrokerConnector] = None,
      feeds: Optional[Dict[str, str]] = None,
  ) -> None:
    self.regime_engine = regime_engine
    self.sentiment_engine = sentiment_engine
    self.broker = broker
    self.feeds = feeds or SOURCES_40
    self.last_research_latency_ms = 0.0
    self.active_feeds_count = 0

  def _fetch_single_feed(
      self, name_url: Tuple[str, str]
  ) -> List[Dict[str, str]]:
    if SHUTDOWN_EVENT.is_set():
      return []
    source, url = name_url
    items: List[Dict[str, str]] = []
    try:
      if feedparser is not None:
        parsed = feedparser.parse(url)
        for entry in parsed.entries[:2]:
          items.append({
              "source": source,
              "title": getattr(entry, "title", "Untitled").strip(),
              "published": getattr(entry, "published", ""),
          })
      else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
          root = ET.fromstring(resp.read())
        for item in root.findall(".//item")[:2]:
          title_el = item.find("title")
          pub_el = item.find("pubDate")
          if title_el is not None and title_el.text:
            items.append({
                "source": source,
                "title": title_el.text.strip(),
                "published": (
                    pub_el.text.strip()
                    if pub_el is not None and pub_el.text
                    else ""
                ),
            })
    except Exception:
      pass
    return items

  def _get_ohlc_frames(
      self, pair: str
  ) -> Tuple[
      Optional[pd.DataFrame],
      Optional[pd.DataFrame],
      Optional[pd.DataFrame],
      str,
  ]:
    if self.broker is not None:
      try:
        df_1h = self.broker.get_candles_df(pair, granularity="H1", count=80)
        df_4h = self.broker.get_candles_df(pair, granularity="H4", count=60)
        df_15m = self.broker.get_candles_df(pair, granularity="M15", count=60)
        if df_1h is not None and not df_1h.empty:
          return df_1h, df_4h, df_15m, "OANDA_V20_CANDLES"
      except Exception:
        pass

    if yf is not None:
      try:
        df_1h = yf.Ticker(pair).history(period="5d", interval="1h")
        df_15m = yf.Ticker(pair).history(period="2d", interval="15m")
        return df_1h, None, df_15m, "YFINANCE_FALLBACK"
      except Exception:
        pass

    return None, None, None, "STATIC_FALLBACK"

  def gather_market_state(self, pairs: List[str]) -> Dict[str, Any]:
    t0 = time.time()
    prices: Dict[str, float] = {}
    quotes: Dict[str, Dict[str, float]] = {}
    regimes: Dict[str, Dict[str, Any]] = {}
    candle_source = "STATIC_FALLBACK"
    fallback_rates = {
        "EURUSD=X": 1.0850,
        "GBPUSD=X": 1.2750,
        "USDJPY=X": 151.20,
    }

    if self.broker is not None:
      try:
        quotes = self.broker.get_live_quotes(pairs)
      except Exception as exc:
        print(
            f"[OANDA Pricing Warning] {exc} — falling back to candles.",
            flush=True,
        )

    for pair in pairs:
      df_1h, df_4h, df_15m, src = self._get_ohlc_frames(pair)
      if src != "STATIC_FALLBACK":
        candle_source = src

      if pair in quotes:
        prices[pair] = quotes[pair]["mid"]
      elif df_1h is not None and not df_1h.empty:
        prices[pair] = round(float(df_1h["Close"].iloc[-1]), 5)
        quotes[pair] = {
            "bid": prices[pair],
            "ask": prices[pair],
            "mid": prices[pair],
            "spread_pips": 0.0,
        }
      else:
        prices[pair] = fallback_rates.get(pair, 1.0)
        quotes[pair] = {
            "bid": prices[pair],
            "ask": prices[pair],
            "mid": prices[pair],
            "spread_pips": 0.0,
        }

      regimes[pair] = self.regime_engine.classify_multi_timeframe(
          pair, df_1h, df_4h, df_15m
      )

    headlines: List[Dict[str, str]] = []
    sources_responding = set()
    with ThreadPoolExecutor(max_workers=6) as pool:
      for batch in pool.map(self._fetch_single_feed, self.feeds.items()):
        if batch:
          sources_responding.add(batch[0]["source"])
        headlines.extend(batch)

    self.active_feeds_count = len(sources_responding)
    if not headlines:
      headlines = [
          {
              "source": "FallbackFeed",
              "title": "FX session liquidity normal across major pairs",
              "published": "",
          }
      ]

    shock_status = self.sentiment_engine.evaluate_shock_filter(headlines)
    window_open, session_label = SessionAndBlackoutGuard.check_trading_window()
    self.last_research_latency_ms = round((time.time() - t0) * 1000, 1)

    return {
        "timestamp_utc": utc_now(),
        "prices": prices,
        "quotes": quotes,
        "regimes": regimes,
        "headlines": headlines[:25],
        "shock_filter": shock_status,
        "session_window": {
            "entries_allowed": window_open,
            "session_label": session_label,
        },
        "telemetry": {
            "research_latency_ms": self.last_research_latency_ms,
            "active_feeds_count": self.active_feeds_count,
            "total_feeds_configured": len(self.feeds),
            "candle_source": candle_source,
            "oanda_quotes_live": len(quotes) > 0 and self.broker is not None,
        },
    }


class AnalystAgent:
  """Adaptive thesis generator using multi-timeframe indicators (4H/1H/15M) & regime edge."""

  def __init__(self, rotator: VertexAIClientPool, memory: EcosystemMemory) -> None:
    self.rotator = rotator
    self.memory = memory

  def generate_thesis(
      self,
      pair: str,
      market_state: Dict[str, Any],
      portfolio_snapshot: Dict[str, Any],
  ) -> Dict[str, Any]:
    regime_info = market_state["regimes"].get(pair, {})
    active_regime = str(regime_info.get("regime", "UNKNOWN"))
    regime_edge = self.memory.regime_stats.get(active_regime, {})
    quote_info = market_state.get("quotes", {}).get(pair, {})
    session_info = market_state.get("session_window", {})
    rules_text = (
        "\n".join(f"- {r}" for r in self.memory.learned_rules)
        or "- Require 4H and 1H trend alignment for trend entries."
    )
    refinement = self.memory.prompt_refinements.get("AnalystAgent", "")
    pair_history = [
        t
        for t in self.memory.attribution_ledger[-15:]
        if t.get("pair") == pair
    ][-5:]

    prompt = f"""
You are the Analyst Agent. Generate a trade thesis for {pair} and output ONLY valid JSON.
Live Quote (OANDA Bid/Ask/Spread): {json.dumps(quote_info)}
Session Window: {json.dumps(session_info)}
Multi-Timeframe Technicals & Regime (4H/1H/15M + RSI): {json.dumps(regime_info)}
Historical Edge in {active_regime}: {json.dumps(regime_edge)}
Macro Sentiment: {json.dumps(market_state.get("shock_filter", {}))}
Headlines: {json.dumps(market_state.get("headlines", [])[:12])}
Portfolio: {json.dumps(portfolio_snapshot)}
Recent Closed Outcomes on {pair}: {json.dumps(pair_history)}
Learned Rules:
{rules_text}
Professor Refinement: {refinement}

STATISTICAL EDGE & BOUNDARY RULE: Only recommend BUY or SELL when 4H/1H/15M
technicals, RSI, and regime edge confirm a real statistical advantage with at
least 1.4:1 reward-to-risk. If signals conflict or edge is weak, output HOLD.
Hard risk caps (1.0% per-trade risk, 2.0% daily loss limit, 8.0% max drawdown)
are enforced externally by RiskManagerAgent and cannot be overridden.

Return JSON:
- "pair": string
- "action": "BUY" | "SELL" | "HOLD"
- "confidence": float 0.0 to 1.0
- "stop_loss_pips": float
- "take_profit_pips": float
- "thesis": concise 1-2 sentence rationale
"""
    raw = generate_with_fallback(
        rotator=self.rotator,
        prompt=prompt,
        system_instruction="Output strictly valid JSON.",
        temperature=0.2,
        response_json=True,
    )
    fallback = {
        "pair": pair,
        "action": "HOLD",
        "confidence": 0.4,
        "stop_loss_pips": 25.0,
        "take_profit_pips": 50.0,
        "thesis": "Insufficient multi-timeframe alignment; holding.",
    }
    parsed = parse_json_safe(raw, fallback)
    parsed["pair"] = pair
    if parsed.get("action") not in ("BUY", "SELL", "HOLD"):
      parsed["action"] = "HOLD"
    parsed["confidence"] = round(
        min(max(float(parsed.get("confidence", 0.0)), 0.0), 1.0), 4
    )
    return parsed


class CorrelationGuardAgent:
  """Caps net directional USD exposure across correlated major pairs."""

  MAX_NET_USD_DIRECTIONAL_RISK_PCT: Final[float] = 1.75

  def __init__(self, memory: EcosystemMemory) -> None:
    self.memory = memory

  def _usd_direction(self, pair: str, side: str) -> int:
    clean = pair.upper().replace("=X", "").replace("_", "")
    if clean.startswith("USD"):
      return 1 if side in ("BUY", "LONG") else -1
    if clean.endswith("USD"):
      return -1 if side in ("BUY", "LONG") else 1
    return 0

  def evaluate_correlation(
      self,
      pair: str,
      action: str,
      proposed_risk_usd: float,
      equity_usd: float,
  ) -> Dict[str, Any]:
    if action not in ("BUY", "SELL") or equity_usd <= 0:
      return {"vote": "APPROVE", "reason": "No directional USD exposure added."}

    new_dir = self._usd_direction(pair, action)
    if new_dir == 0:
      return {"vote": "APPROVE", "reason": "Non-USD cross pair."}

    same_dir_risk_usd = proposed_risk_usd
    for pos in self.memory.portfolio.positions:
      pos_dir = self._usd_direction(pos["pair"], pos["side"])
      if pos_dir == new_dir:
        same_dir_risk_usd += float(
            pos.get("risk_budget_usd", equity_usd * 0.01)
        )

    total_usd_risk_pct = (same_dir_risk_usd / equity_usd) * 100.0
    if total_usd_risk_pct > self.MAX_NET_USD_DIRECTIONAL_RISK_PCT:
      dir_label = "LONG_USD" if new_dir > 0 else "SHORT_USD"
      return {
          "vote": "REJECT",
          "reason": (
              f"CORRELATION VETO: Aggregate {dir_label} risk"
              f" ({total_usd_risk_pct:.2f}%) exceeds"
              f" {self.MAX_NET_USD_DIRECTIONAL_RISK_PCT}% portfolio cap."
          ),
      }

    return {
        "vote": "APPROVE",
        "reason": (
            f"Net USD directional exposure within cap ({total_usd_risk_pct:.2f}%)."
        ),
    }


class RiskManagerAgent:
  """Enforces immutable risk caps, drawdown scaling, USD pip conversion, and regime edge gates."""

  MAX_OPEN_POSITIONS: Final[int] = 3
  MAX_RISK_PER_TRADE_PCT: Final[float] = 1.0
  MAX_DAILY_LOSS_PCT: Final[float] = 2.0
  MAX_DRAWDOWN_PCT: Final[float] = 8.0
  DRAWDOWN_THROTTLE_PCT: Final[float] = 4.5
  MIN_CONFIDENCE_FLOOR: Final[float] = 0.55
  MAX_SPREAD_PIPS: Final[float] = 4.0
  MIN_STOP_PIPS: Final[float] = 8.0
  MIN_TP_PIPS: Final[float] = 12.0
  MIN_RR_RATIO: Final[float] = 1.35
  MIN_REGIME_SAMPLE_FOR_GATE: Final[int] = 8

  def __init__(
      self,
      memory: EcosystemMemory,
      monte_carlo: MonteCarloSimulator,
  ) -> None:
    self.memory = memory
    self.monte_carlo = monte_carlo

  def evaluate_risk(
      self,
      thesis: Dict[str, Any],
      snapshot: Dict[str, Any],
      quote_info: Dict[str, float],
      regime_info: Dict[str, Any],
      session_window: Dict[str, Any],
  ) -> Dict[str, Any]:
    self.memory.portfolio.ensure_current_session()

    if not session_window.get("entries_allowed", True):
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": (
              f"SESSION BLACKOUT VETO: {session_window.get('session_label')}"
          ),
      }

    dd_pct = float(snapshot.get("drawdown_pct", 0.0))
    if dd_pct >= self.MAX_DRAWDOWN_PCT:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": (
              f"HARD VETO: Max drawdown circuit breaker ({dd_pct}%"
              f" >= {self.MAX_DRAWDOWN_PCT}%) active."
          ),
      }

    daily_loss_pct = float(snapshot.get("daily_loss_pct", 0.0))
    if daily_loss_pct >= self.MAX_DAILY_LOSS_PCT:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": (
              f"HARD VETO: Daily loss limit reached (-{daily_loss_pct:.2f}% >="
              f" -{self.MAX_DAILY_LOSS_PCT:.2f}%). Entries locked until next"
              " session."
          ),
      }

    action = thesis.get("action", "HOLD")
    if action == "HOLD":
      return {"vote": "REJECT", "units": 0.0, "reason": "Thesis is HOLD."}

    active_regime = str(regime_info.get("regime", "UNKNOWN"))
    r_stat = self.memory.regime_stats.get(active_regime, {})
    r_trades = int(r_stat.get("trades", 0))
    if r_trades >= self.MIN_REGIME_SAMPLE_FOR_GATE:
      r_expectancy = float(r_stat.get("total_pnl", 0.0)) / r_trades
      if r_expectancy <= 0.0:
        return {
            "vote": "REJECT",
            "units": 0.0,
            "reason": (
                f"STATISTICAL EDGE VETO: Regime {active_regime} has negative"
                f" expectancy (${r_expectancy:.2f}/trade over {r_trades}"
                " trades)."
            ),
        }

    if len(self.memory.portfolio.positions) >= self.MAX_OPEN_POSITIONS:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": (
              f"HARD VETO: Max open positions ({self.MAX_OPEN_POSITIONS})"
              " reached."
          ),
      }

    confidence = min(max(float(thesis.get("confidence", 0.0)), 0.0), 1.0)
    if confidence < self.MIN_CONFIDENCE_FLOOR:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": (
              f"HARD VETO: Confidence {confidence:.2f} below"
              f" {self.MIN_CONFIDENCE_FLOOR:.2f} floor."
          ),
      }

    spread_pips = float(quote_info.get("spread_pips", 0.0))
    if spread_pips > self.MAX_SPREAD_PIPS:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": (
              f"HARD VETO: Live spread {spread_pips} pips exceeds"
              f" {self.MAX_SPREAD_PIPS} pip cap."
          ),
      }

    entry_price = float(
        quote_info.get("ask") if action == "BUY" else quote_info.get("bid")
    )

    pip_size = 0.01 if "JPY" in thesis["pair"] else 0.0001
    stop_pips = max(
        float(thesis.get("stop_loss_pips", 25.0)), self.MIN_STOP_PIPS
    )
    tp_pips = max(float(thesis.get("take_profit_pips", 50.0)), self.MIN_TP_PIPS)

    if (tp_pips / stop_pips) < self.MIN_RR_RATIO:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": (
              f"STATISTICAL EDGE VETO: Reward/Risk {tp_pips / stop_pips:.2f} below"
              f" {self.MIN_RR_RATIO} minimum."
          ),
      }

    stop_distance = stop_pips * pip_size
    tp_distance = tp_pips * pip_size
    side = "LONG" if action == "BUY" else "SHORT"

    mc_stats = self.monte_carlo.simulate_sizing_multiplier(
        spot_price=entry_price,
        atr=float(regime_info.get("atr", 15 * pip_size)),
        side=side,
        stop_distance=stop_distance,
        take_profit_distance=tp_distance,
    )
    if mc_stats["size_multiplier"] <= 0.0:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "monte_carlo": mc_stats,
          "reason": (
              f"HARD VETO: Fat-tailed MC stop-hit prob {mc_stats['stop_hit_prob']}"
              " exceeds tail threshold."
          ),
      }

    dd_scale = 0.5 if dd_pct >= self.DRAWDOWN_THROTTLE_PCT else 1.0

    remaining_daily_budget = max(
        (
            snapshot["session_start_equity_usd"]
            * (self.MAX_DAILY_LOSS_PCT / 100.0)
        )
        + snapshot["daily_realized_pnl"],
        0.0,
    )
    per_trade_budget = (
        snapshot["equity_usd"] * (self.MAX_RISK_PER_TRADE_PCT / 100.0) * dd_scale
    )
    risk_budget_usd = min(per_trade_budget, remaining_daily_budget)

    if risk_budget_usd <= 0.0:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": "HARD VETO: Zero remaining daily risk budget.",
      }

    usd_per_price_unit = compute_usd_per_price_unit(thesis["pair"], entry_price)
    usd_risk_per_unit = max(stop_distance * usd_per_price_unit, 1e-8)
    raw_units = (
        (risk_budget_usd / usd_risk_per_unit)
        * confidence
        * mc_stats["size_multiplier"]
    )
    max_notional_units = (snapshot["cash_usd"] * 2.5) / max(
        entry_price * usd_per_price_unit, 0.01
    )
    units = round(min(raw_units, max_notional_units), 0)

    if units < 1:
      return {"vote": "REJECT", "units": 0.0, "reason": "Zero calculated size."}

    return {
        "vote": "APPROVE",
        "units": units,
        "entry_price": entry_price,
        "stop_distance": stop_distance,
        "tp_distance": tp_distance,
        "risk_budget_usd": round(risk_budget_usd, 2),
        "usd_per_price_unit": round(usd_per_price_unit, 6),
        "spread_pips": spread_pips,
        "monte_carlo": mc_stats,
        "reason": (
            f"Approved {int(units)} units @ {entry_price}"
            f" (risk=${risk_budget_usd:.2f}, dd_scale={dd_scale},"
            f" MC={mc_stats['size_multiplier']})."
        ),
    }


class PortfolioManagerAgent:
  """Evaluates capital concentration, unrealized bid/ask PnL, and casts final portfolio vote."""

  def __init__(self, memory: EcosystemMemory) -> None:
    self.memory = memory

  def get_snapshot(
      self,
      live_prices: Dict[str, float],
      quotes: Optional[Dict[str, Dict[str, float]]] = None,
  ) -> Dict[str, Any]:
    p = self.memory.portfolio
    p.ensure_current_session()
    unrealized = 0.0
    for pos in p.positions:
      pair = pos["pair"]
      q = (quotes or {}).get(pair, {})
      if pos["side"] == "LONG":
        mark_price = float(
            q.get("bid", live_prices.get(pair, pos["entry_price"]))
        )
        diff = mark_price - pos["entry_price"]
      else:
        mark_price = float(
            q.get("ask", live_prices.get(pair, pos["entry_price"]))
        )
        diff = pos["entry_price"] - mark_price
      usd_mult = float(
          pos.get(
              "usd_per_price_unit",
              compute_usd_per_price_unit(pair, mark_price),
          )
      )
      unrealized += diff * pos["remaining_units"] * usd_mult

    p.equity_usd = round(p.cash_usd + unrealized, 2)
    if p.equity_usd > p.peak_equity_usd:
      p.peak_equity_usd = p.equity_usd

    drawdown_pct = 0.0
    if p.peak_equity_usd > 0:
      drawdown_pct = round(
          ((p.peak_equity_usd - p.equity_usd) / p.peak_equity_usd) * 100, 2
      )

    daily_loss_pct = 0.0
    if p.session_start_equity_usd > 0 and p.daily_realized_pnl < 0:
      daily_loss_pct = round(
          (abs(p.daily_realized_pnl) / p.session_start_equity_usd) * 100, 2
      )

    return {
        "cash_usd": round(p.cash_usd, 2),
        "equity_usd": p.equity_usd,
        "peak_equity_usd": round(p.peak_equity_usd, 2),
        "session_start_equity_usd": round(p.session_start_equity_usd, 2),
        "unrealized_pnl": round(unrealized, 2),
        "daily_realized_pnl": round(p.daily_realized_pnl, 2),
        "daily_loss_pct": daily_loss_pct,
        "daily_trading_date": p.daily_trading_date,
        "drawdown_pct": drawdown_pct,
        "margin_used_usd": round(p.margin_used_usd, 2),
        "margin_available_usd": round(p.margin_available_usd, 2),
        "open_positions": len(p.positions),
    }

  def evaluate_allocation(
      self,
      thesis: Dict[str, Any],
      risk_eval: Dict[str, Any],
      regime_info: Dict[str, Any],
      corr_eval: Dict[str, Any],
  ) -> Dict[str, Any]:
    pair = thesis["pair"]
    existing_pairs = [pos["pair"] for pos in self.memory.portfolio.positions]
    if pair in existing_pairs:
      return {
          "vote": "REJECT",
          "reason": f"Already holding an active position in {pair}.",
      }

    if regime_info.get("regime") == "HIGH_VOL_BREAKDOWN" and float(
        thesis.get("confidence", 0.0)
    ) < 0.72:
      return {
          "vote": "REJECT",
          "reason": "High-volatility breakdown requires >= 0.72 confidence.",
      }

    if corr_eval.get("vote") != "APPROVE":
      return {
          "vote": "REJECT",
          "reason": corr_eval.get("reason", "Correlation cap exceeded."),
      }

    if risk_eval.get("vote") != "APPROVE":
      return {
          "vote": "REJECT",
          "reason": f"Deferring to RiskManager block: {risk_eval.get('reason')}",
      }

    return {
        "vote": "APPROVE",
        "reason": f"Capital & USD correlation cleared for {pair}.",
    }


class ConsensusDebateNode:
  """Reconciles independent votes from Analyst, Risk Manager, Correlation Guard & PM."""

  def __init__(self, rotator: VertexAIClientPool, memory: EcosystemMemory) -> None:
    self.rotator = rotator
    self.memory = memory

  def resolve(
      self,
      pair: str,
      thesis: Dict[str, Any],
      risk_eval: Dict[str, Any],
      pm_eval: Dict[str, Any],
      corr_eval: Dict[str, Any],
  ) -> Dict[str, Any]:
    analyst_vote = "APPROVE" if thesis.get("action") in ("BUY", "SELL") else "REJECT"
    risk_vote = risk_eval.get("vote", "REJECT")
    pm_vote = pm_eval.get("vote", "REJECT")
    corr_vote = corr_eval.get("vote", "REJECT")

    weights = self.memory.agent_weights
    votes_map = {
        "AnalystAgent": {
            "vote": analyst_vote,
            "detail": thesis.get("thesis", ""),
        },
        "RiskManagerAgent": {
            "vote": risk_vote,
            "detail": risk_eval.get("reason", ""),
        },
        "CorrelationGuardAgent": {
            "vote": corr_vote,
            "detail": corr_eval.get("reason", ""),
        },
        "PortfolioManagerAgent": {
            "vote": pm_vote,
            "detail": pm_eval.get("reason", ""),
        },
    }

    if (
        risk_vote == "REJECT"
        or pm_vote == "REJECT"
        or analyst_vote == "REJECT"
        or corr_vote == "REJECT"
    ):
      consensus_status = "REJECTED"
      reconciliation_note = "Unanimous hold or defensive veto upheld."
      if analyst_vote == "APPROVE" and (
          risk_vote == "REJECT" or pm_vote == "REJECT" or corr_vote == "REJECT"
      ):
        prompt = f"""
Reconcile this multi-agent trading debate for {pair} in 1 concise sentence:
- Analyst ({analyst_vote}): {thesis.get('thesis')}
- RiskManager ({risk_vote}): {risk_eval.get('reason')}
- CorrelationGuard ({corr_vote}): {corr_eval.get('reason')}
- PortfolioManager ({pm_vote}): {pm_eval.get('reason')}
Explain why the defensive veto governs execution.
"""
        try:
          reconciliation_note = generate_with_fallback(
              rotator=self.rotator,
              prompt=prompt,
              system_instruction="Be concise and objective.",
              temperature=0.1,
              response_json=False,
          )
        except Exception:
          reconciliation_note = (
              f"Vetoed: {risk_eval.get('reason')} | {corr_eval.get('reason')}"
          )
    else:
      weighted_score = (
          weights.get("AnalystAgent", 1.0)
          + weights.get("RiskManagerAgent", 1.0)
          + weights.get("PortfolioManagerAgent", 1.0)
      )
      consensus_status = "APPROVED" if weighted_score >= 2.2 else "REJECTED"
      reconciliation_note = (
          f"4/4 Consensus reached (weighted_score={weighted_score:.2f})."
      )

    debate_record = {
        "timestamp": utc_now(),
        "pair": pair,
        "consensus": consensus_status,
        "votes": votes_map,
        "reconciliation": reconciliation_note,
    }
    self.memory.debate_logs.append(debate_record)
    return debate_record


# ==============================================================================
# 9. DYNAMIC TRADE MANAGER & EXECUTOR AGENT
# ==============================================================================
class DynamicTradeManager:
  """Trails stop-losses using live OANDA bid/ask quotes and scales out 50% at +1.5x ATR."""

  def __init__(
      self,
      memory: EcosystemMemory,
      attribution_engine: AlphaAttributionEngine,
      broker: Optional[LiveBrokerConnector] = None,
      is_shadow: bool = False,
  ) -> None:
    self.memory = memory
    self.attribution = attribution_engine
    self.broker = broker
    self.is_shadow = is_shadow

  def manage_open_positions(
      self,
      live_prices: Dict[str, float],
      regimes: Dict[str, Dict[str, Any]],
      quotes: Optional[Dict[str, Dict[str, float]]] = None,
  ) -> List[Dict[str, Any]]:
    self.memory.portfolio.ensure_current_session()
    events: List[Dict[str, Any]] = []
    remaining_positions: List[Dict[str, Any]] = []

    for pos in self.memory.portfolio.positions:
      pair = pos["pair"]
      side = pos["side"]
      q = (quotes or {}).get(pair, {})
      if side == "LONG":
        spot = float(q.get("bid", live_prices.get(pair, pos["entry_price"])))
      else:
        spot = float(q.get("ask", live_prices.get(pair, pos["entry_price"])))

      entry = float(pos["entry_price"])
      sl = float(pos["stop_loss"])
      tp = float(pos["take_profit"])
      units = float(pos["remaining_units"])
      usd_mult = float(
          pos.get(
              "usd_per_price_unit", compute_usd_per_price_unit(pair, spot)
          )
      )
      atr = float(
          regimes.get(pair, {}).get("atr", pos.get("atr_at_entry", 0.0015))
      )
      decimals = 3 if "JPY" in pair else 5

      hit_sl = (spot <= sl) if side == "LONG" else (spot >= sl)
      hit_tp = (spot >= tp) if side == "LONG" else (spot <= tp)

      if hit_sl or hit_tp:
        exit_price = sl if hit_sl else tp
        reason = "STOP_LOSS_HIT" if hit_sl else "TAKE_PROFIT_HIT"
        pnl = (
            ((exit_price - entry) if side == "LONG" else (entry - exit_price))
            * units
            * usd_mult
        )
        total_trade_pnl = round(
            float(pos.get("realized_partial_pnl", 0.0)) + pnl, 2
        )
        self.memory.portfolio.cash_usd = round(
            self.memory.portfolio.cash_usd + pnl, 2
        )
        self.memory.portfolio.daily_realized_pnl = round(
            self.memory.portfolio.daily_realized_pnl + pnl, 2
        )
        self.memory.portfolio.trade_history.append({
            **pos,
            "status": "CLOSED",
            "exit_price": exit_price,
            "exit_reason": reason,
            "realized_pnl": total_trade_pnl,
            "closed_at": utc_now(),
        })
        self.attribution.record_closed_trade(
            pos, exit_price, reason, total_trade_pnl
        )
        if not self.is_shadow and self.broker is not None:
          try:
            self.broker.close_instrument_position(pair)
          except Exception as exc:
            print(f"[Broker Close Warning] {pair}: {exc}", flush=True)

        events.append({"pair": pair, "event": reason, "pnl": total_trade_pnl})
        continue

      unrealized_move = (spot - entry) if side == "LONG" else (entry - spot)
      if not pos.get("scaled_out", False) and unrealized_move >= (1.5 * atr):
        scale_units = int(round(units * 0.5))
        if scale_units > 0:
          partial_pnl = unrealized_move * scale_units * usd_mult
          self.memory.portfolio.cash_usd = round(
              self.memory.portfolio.cash_usd + partial_pnl, 2
          )
          self.memory.portfolio.daily_realized_pnl = round(
              self.memory.portfolio.daily_realized_pnl + partial_pnl, 2
          )
          pos["realized_partial_pnl"] = round(
              float(pos.get("realized_partial_pnl", 0.0)) + partial_pnl, 2
          )
          pos["remaining_units"] = round(units - scale_units, 2)
          pos["scaled_out"] = True
          pos["stop_loss"] = round(entry, decimals)
          if not self.is_shadow and self.broker is not None:
            try:
              self.broker.close_instrument_position(
                  pair, units_to_close=scale_units
              )
            except Exception as exc:
              print(f"[Broker Partial Close Warning] {pair}: {exc}", flush=True)
          events.append({
              "pair": pair,
              "event": "SCALE_OUT_50_AND_BREAKEVEN",
              "realized_pnl": round(partial_pnl, 2),
              "new_sl": pos["stop_loss"],
          })

      if unrealized_move > atr:
        if side == "LONG":
          trailed_sl = round(spot - (1.2 * atr), decimals)
          if trailed_sl > float(pos["stop_loss"]):
            pos["stop_loss"] = trailed_sl
            events.append(
                {"pair": pair, "event": "TRAIL_SL", "new_sl": trailed_sl}
            )
        else:
          trailed_sl = round(spot + (1.2 * atr), decimals)
          if trailed_sl < float(pos["stop_loss"]):
            pos["stop_loss"] = trailed_sl
            events.append(
                {"pair": pair, "event": "TRAIL_SL", "new_sl": trailed_sl}
            )

      remaining_positions.append(pos)

    self.memory.portfolio.positions = remaining_positions
    return events


class ExecutorAgent:
  """Routes consensus-approved orders with idempotent IDs and tracks fill slippage."""

  def __init__(
      self,
      memory: EcosystemMemory,
      broker: Optional[LiveBrokerConnector] = None,
      is_shadow: bool = False,
  ) -> None:
    self.memory = memory
    self.broker = broker
    self.is_shadow = is_shadow

  def execute(
      self,
      thesis: Dict[str, Any],
      risk_eval: Dict[str, Any],
      debate: Dict[str, Any],
      regime_info: Dict[str, Any],
  ) -> Dict[str, Any]:
    if debate.get("consensus") != "APPROVED":
      return {
          "status": "SKIPPED",
          "reason": debate.get("reconciliation", "Consensus rejected."),
      }

    pair = thesis["pair"]
    side = "LONG" if thesis["action"] == "BUY" else "SHORT"
    requested_price = float(risk_eval["entry_price"])
    entry_price = requested_price
    stop_distance = float(risk_eval["stop_distance"])
    tp_distance = float(risk_eval["tp_distance"])
    units = float(risk_eval["units"])
    decimals = 3 if "JPY" in pair else 5
    pip_size = 0.01 if "JPY" in pair else 0.0001

    stop_loss = round(
        entry_price - stop_distance
        if side == "LONG"
        else entry_price + stop_distance,
        decimals,
    )
    take_profit = round(
        entry_price + tp_distance
        if side == "LONG"
        else entry_price - tp_distance,
        decimals,
    )

    pos_id = f"{'SHD' if self.is_shadow else 'LIVE'}-{pair.replace('=X', '')}-{int(time.time())}"
    slippage_pips = 0.0
    broker_response = None

    if not self.is_shadow and self.broker is not None:
      broker_response = self.broker.execute_order(
          pair=pair,
          side=side,
          units=units,
          client_order_id=pos_id,
          stop_loss=stop_loss,
          take_profit=take_profit,
      )
      fill_tx = broker_response.get("orderFillTransaction", {})
      if fill_tx.get("price"):
        entry_price = round(float(fill_tx["price"]), decimals)
        slippage_pips = round(
            (
                (entry_price - requested_price)
                if side == "LONG"
                else (requested_price - entry_price)
            )
            / pip_size,
            2,
        )
        self.broker.slippage_samples_pips.append(slippage_pips)
        self.broker.slippage_samples_pips = self.broker.slippage_samples_pips[
            -50:
        ]
        stop_loss = round(
            entry_price - stop_distance
            if side == "LONG"
            else entry_price + stop_distance,
            decimals,
        )
        take_profit = round(
            entry_price + tp_distance
            if side == "LONG"
            else entry_price - tp_distance,
            decimals,
        )

    position = Position(
        position_id=pos_id,
        pair=pair,
        side=side,
        initial_units=units,
        remaining_units=units,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        atr_at_entry=float(regime_info.get("atr", stop_distance)),
        regime_at_entry=str(regime_info.get("regime", "UNKNOWN")),
        risk_budget_usd=float(risk_eval.get("risk_budget_usd", 0.0)),
        usd_per_price_unit=float(risk_eval.get("usd_per_price_unit", 1.0)),
        spread_pips_at_entry=float(risk_eval.get("spread_pips", 0.0)),
        slippage_pips_at_entry=slippage_pips,
        active_rule_ids=list(self.memory.learned_rules[-10:]),
        agent_attribution=debate.get("votes", {}),
    )
    pos_dict = asdict(position)
    self.memory.portfolio.positions.append(pos_dict)
    self.memory.portfolio.trade_history.append({
        **pos_dict,
        "status": "OPENED",
        "thesis": thesis.get("thesis", ""),
    })

    return {
        "status": "EXECUTED_SHADOW" if self.is_shadow else "EXECUTED_LIVE",
        "position": pos_dict,
        "broker_response": broker_response,
    }


# ==============================================================================
# 10. MODULE-BY-MODULE SELF-AUDIT & AUTOMATED DISCORD EOD REPORTER
# ==============================================================================
class AgentSelfAuditOrchestrator:
  """Prompts all 9 specialized modules to audit their own telemetry and submit formal proposals."""

  MODULES: Final[List[str]] = [
      "Portfolio",
      "Researcher",
      "Analyst",
      "Risk Manager",
      "Executor",
      "State Manager",
      "Memory Bot",
      "Watchdog",
      "Professor",
  ]

  def __init__(
      self,
      rotator: VertexAIClientPool,
      memory: EcosystemMemory,
      store: DecentralizedStateStore,
  ) -> None:
    self.rotator = rotator
    self.memory = memory
    self.store = store

  def collect_module_diagnostics(
      self,
      metrics: Dict[str, Any],
      shadow_equity: Optional[float] = None,
  ) -> Dict[str, Any]:
    wd_stats = self.store.get_watchdog_telemetry()
    veto_reasons = [
        d.get("reconciliation", "")
        for d in self.memory.debate_logs[-20:]
        if d.get("consensus") == "REJECTED"
    ]
    return {
        "Portfolio": {
            "equity_usd": self.memory.portfolio.equity_usd,
            "daily_realized_pnl": self.memory.portfolio.daily_realized_pnl,
            "margin_used_usd": self.memory.portfolio.margin_used_usd,
            "financing_usd": self.memory.portfolio.financing_usd,
            "sharpe_ratio": metrics.get("sharpe_ratio"),
            "sortino_ratio": metrics.get("sortino_ratio"),
            "shadow_equity_usd": shadow_equity,
        },
        "Researcher": self.memory.module_telemetry.get("researcher", {}),
        "Analyst": {
            "agent_weight": self.memory.agent_weights.get("AnalystAgent", 1.0),
            "active_refinement": self.memory.prompt_refinements.get(
                "AnalystAgent", ""
            ),
            "recent_losses_count": len(self.memory.error_repository),
        },
        "Risk Manager": {
            "agent_weight": self.memory.agent_weights.get(
                "RiskManagerAgent", 1.0
            ),
            "regime_stats": self.memory.regime_stats,
            "recent_vetoes": veto_reasons[-6:],
        },
        "Executor": self.memory.module_telemetry.get("executor", {}),
        "State Manager": {
            "redis_connected": self.store.redis_connected,
            "last_save_latency_ms": self.store.last_save_latency_ms,
        },
        "Memory Bot": {
            "learned_rules_count": len(self.memory.learned_rules),
            "rule_ledger": self.memory.rule_ledger,
            "attribution_records": len(self.memory.attribution_ledger),
            "error_records": len(self.memory.error_repository),
        },
        "Watchdog": wd_stats,
        "Professor": {
            "latest_rules": self.memory.learned_rules[-3:],
            "profit_factor": metrics.get("profit_factor"),
        },
    }

  def generate_recommendations(
      self,
      metrics: Dict[str, Any],
      shadow_equity: Optional[float] = None,
  ) -> List[Dict[str, Any]]:
    diagnostics = self.collect_module_diagnostics(metrics, shadow_equity)
    prompt = f"""
You are coordinating the End-of-Day self-audit for Main-Wolly-Street.
Each of the 9 modules has submitted its daily diagnostics:
{json.dumps(diagnostics)}

Analyze every module's performance and generate formal optimization proposals
(for code updates, new specialized AI agents, or strategy/data shifts) where real
shortcomings, missed opportunities, latency bottlenecks, or data gaps appear.
Every recommendation MUST clearly attribute which agent made it and why.

Return ONLY valid JSON with a top-level key "recommendations" containing 4 to 7
high-impact objects, each with:
- "agent": exact module name from {json.dumps(self.MODULES)}
- "proposal_type": "CODE_UPDATE" | "NEW_AGENT" | "STRATEGY_SHIFT"
- "priority": "HIGH" | "MEDIUM" | "LOW"
- "shortcoming": specific bottleneck, data gap, or missed opportunity observed
- "recommendation": concrete technical action or new agent specification
- "rationale": why this improves Sharpe/Sortino or reduces drawdown
"""
    raw = generate_with_fallback(
        rotator=self.rotator,
        prompt=prompt,
        system_instruction="Output strictly valid JSON.",
        temperature=0.25,
        response_json=True,
    )
    fallback = {
        "recommendations": [
            {
                "agent": "Executor",
                "proposal_type": "CODE_UPDATE",
                "priority": "MEDIUM",
                "shortcoming": "Polling OANDA pricing every 60s can lag sudden tick spikes.",
                "recommendation": "Upgrade active trade monitor to OANDA v20 PricingStream for sub-second stop trailing.",
                "rationale": "Reduces exit slippage and improves Sortino downside deviation.",
            }
        ]
    }
    parsed = parse_json_safe(raw, fallback)
    recs = parsed.get("recommendations", [])
    if not isinstance(recs, list):
      recs = fallback["recommendations"]

    timestamp = utc_now()
    for item in recs:
      if isinstance(item, dict):
        item["timestamp"] = timestamp
        self.memory.agent_proposals.append(item)
    return recs


class DiscordEODReporter:
  """Formats and dispatches the daily performance & Agent Recommendations report to Discord."""

  def __init__(self) -> None:
    self.webhook_url = _clean_secret(os.environ.get("DISCORD_WEBHOOK_URL"))

  def send_daily_report(
      self,
      memory: EcosystemMemory,
      snapshot: Dict[str, Any],
      metrics: Dict[str, Any],
      eod_review: Dict[str, Any],
      recommendations: List[Dict[str, Any]],
      shadow_equity: Optional[float] = None,
  ) -> bool:
    session_date = current_fx_session_date()
    if memory.portfolio.last_discord_report_date == session_date:
      return False

    daily_pnl = float(snapshot.get("daily_realized_pnl", 0.0))
    embed_color = 0x2ECC71 if daily_pnl >= 0 else 0xE74C3C

    regime_lines = []
    for r_name, r_data in memory.regime_stats.items():
      t_cnt = int(r_data.get("trades", 0))
      w_cnt = int(r_data.get("wins", 0))
      r_pnl = float(r_data.get("total_pnl", 0.0))
      wr = round((w_cnt / t_cnt) * 100, 1) if t_cnt > 0 else 0.0
      regime_lines.append(
          f"• **{r_name}**: {t_cnt} trades | WR `{wr}%` | Net `${r_pnl:+.2f}`"
      )
    regime_summary = (
        "\n".join(regime_lines)
        if regime_lines
        else "No closed regime sample recorded yet."
    )

    shadow_text = (
        f"${shadow_equity:,.2f}" if shadow_equity is not None else "N/A"
    )

    summary_embed = {
        "title": f"Main-Wolly-Street — End-of-Day Quantitative Report ({session_date})",
        "description": str(
            eod_review.get("eod_summary", "Daily multi-agent cycle complete.")
        )[:3900],
        "color": embed_color,
        "fields": [
            {
                "name": "Live Equity",
                "value": f"`${snapshot.get('equity_usd', 0.0):,.2f}`",
                "inline": True,
            },
            {
                "name": "Session Realized PnL",
                "value": f"`${daily_pnl:+.2f}`",
                "inline": True,
            },
            {
                "name": "Max Drawdown",
                "value": f"`{snapshot.get('drawdown_pct', 0.0):.2f}%` / 8.0%",
                "inline": True,
            },
            {
                "name": "Sharpe Ratio (Ann.)",
                "value": f"`{metrics.get('sharpe_ratio', 0.0):.2f}`",
                "inline": True,
            },
            {
                "name": "Sortino Ratio (Ann.)",
                "value": f"`{metrics.get('sortino_ratio', 0.0):.2f}`",
                "inline": True,
            },
            {
                "name": "Profit Factor / Win Rate",
                "value": (
                    f"`{metrics.get('profit_factor', 0.0):.2f}` |"
                    f" `{metrics.get('win_rate_pct', 0.0):.1f}%`"
                ),
                "inline": True,
            },
            {
                "name": "Shadow Control Benchmark",
                "value": f"`{shadow_text}`",
                "inline": True,
            },
            {
                "name": "Agent Voting Weights",
                "value": (
                    f"Analyst: `{memory.agent_weights.get('AnalystAgent', 1.0):.2f}`"
                    f" | Risk: `{memory.agent_weights.get('RiskManagerAgent', 1.0):.2f}`"
                    f" | PM: `{memory.agent_weights.get('PortfolioManagerAgent', 1.0):.2f}`"
                ),
                "inline": True,
            },
            {
                "name": "Market Regime Statistical Edge",
                "value": regime_summary[:1024],
                "inline": False,
            },
        ],
        "footer": {"text": f"{BUILD_TAG} • Automated EOD Audit"},
        "timestamp": utc_now(),
    }

    rec_fields = []
    for rec in recommendations[:7]:
      agent_name = str(rec.get("agent", "System"))
      p_type = str(rec.get("proposal_type", "OPTIMIZATION"))
      prio = str(rec.get("priority", "MEDIUM"))
      shortcoming = str(rec.get("shortcoming", ""))
      proposal = str(rec.get("recommendation", ""))
      rationale = str(rec.get("rationale", ""))
      field_val = (
          f"**Shortcoming:** {shortcoming}\n"
          f"**Proposal:** {proposal}\n"
          f"**Why:** {rationale}"
      )
      rec_fields.append({
          "name": f"[{prio}] {agent_name} — {p_type}",
          "value": field_val[:1020],
          "inline": False,
      })

    recommendations_embed = {
        "title": "Agent Recommendations & Optimization",
        "description": (
            "Module-by-module self-audit identifying latency bottlenecks, data"
            " gaps, and formal proposals for new agents or strategy shifts:"
        ),
        "color": 0x3498DB,
        "fields": rec_fields
        or [
            {
                "name": "Status",
                "value": "All modules operating within nominal parameters.",
                "inline": False,
            }
        ],
        "footer": {"text": "Attributed Self-Improvement Proposals"},
    }

    print(
        "\n==================== DISCORD EOD REPORT ====================\n"
        f"{json.dumps({'summary': summary_embed, 'recommendations': recommendations_embed}, indent=2)}\n"
        "============================================================\n",
        flush=True,
    )

    if not self.webhook_url:
      print(
          "[Discord Reporter] DISCORD_WEBHOOK_URL not set — report logged to"
          " stdout and saved to Redis.",
          flush=True,
      )
      memory.portfolio.last_discord_report_date = session_date
      return False

    try:
      resp = requests.post(
          self.webhook_url,
          json={
              "username": "Main-Wolly-Street EOD",
              "embeds": [summary_embed, recommendations_embed],
          },
          timeout=8,
      )
      resp.raise_for_status()
      memory.portfolio.last_discord_report_date = session_date
      print(
          "[Discord Reporter] Automated EOD report delivered to Discord.",
          flush=True,
      )
      return True
    except Exception as exc:
      print(f"[Discord Reporter Error] Failed to post webhook: {exc}", flush=True)
      return False


# ==============================================================================
# 11. MULTI-AGENT STATE GRAPH & FAST POSITION MONITOR
# ==============================================================================
def run_agent_graph_cycle(
    rotator: VertexAIClientPool,
    store: DecentralizedStateStore,
    market_state: Dict[str, Any],
    pairs: List[str],
    broker: Optional[LiveBrokerConnector] = None,
    is_shadow: bool = False,
    shadow_equity_ref: Optional[float] = None,
) -> EcosystemMemory:
  tag = "SHADOW" if is_shadow else "LIVE"
  memory = EcosystemMemory.load(store)
  if "telemetry" in market_state:
    memory.module_telemetry["researcher"] = market_state["telemetry"]

  attribution = AlphaAttributionEngine(memory)
  reconcile_with_oanda_ledger(
      memory, attribution, broker, market_state["prices"], is_shadow=is_shadow
  )

  trade_mgr = DynamicTradeManager(
      memory, attribution, broker=broker, is_shadow=is_shadow
  )
  pm_agent = PortfolioManagerAgent(memory)
  analyst_agent = AnalystAgent(rotator, memory)
  risk_agent = RiskManagerAgent(memory, MonteCarloSimulator())
  corr_guard = CorrelationGuardAgent(memory)
  debate_node = ConsensusDebateNode(rotator, memory)
  executor_agent = ExecutorAgent(memory, broker=broker, is_shadow=is_shadow)
  professor_agent = ProfessorAgent(rotator, memory)

  if not is_shadow:
    store.publish_heartbeat(
        liveness=True,
        readiness=True,
        cycle_stage="TRADE_MANAGEMENT",
        open_positions_count=len(memory.portfolio.positions),
        max_expected_delay_sec=300,
    )

  quotes = market_state.get("quotes", {})
  mgmt_events = trade_mgr.manage_open_positions(
      market_state["prices"], market_state["regimes"], quotes=quotes
  )
  if mgmt_events:
    print(f"[{tag} TradeMgr] Events: {json.dumps(mgmt_events)}", flush=True)
  memory.save(store, stage="POST_TRADE_MGMT")

  shock = market_state.get("shock_filter", {})
  if shock.get("pause_execution") or SHUTDOWN_EVENT.is_set():
    if shock.get("pause_execution"):
      print(
          f"[{tag} ShockFilter PAUSED] {shock.get('reason')} — skipping new"
          " entries.",
          flush=True,
      )
    memory.save(store, stage="SHOCK_PAUSED")
    return memory

  initial_snapshot = pm_agent.get_snapshot(
      market_state["prices"], quotes=quotes
  )
  print(f"[{tag} Portfolio] {json.dumps(initial_snapshot)}", flush=True)

  session_window = market_state.get(
      "session_window", {"entries_allowed": True, "session_label": "OPEN"}
  )

  for pair in pairs:
    if SHUTDOWN_EVENT.is_set():
      break
    snapshot = pm_agent.get_snapshot(market_state["prices"], quotes=quotes)
    if not is_shadow:
      store.publish_heartbeat(
          liveness=True,
          readiness=True,
          cycle_stage=f"DEBATE_{pair}",
          open_positions_count=len(memory.portfolio.positions),
          max_expected_delay_sec=300,
      )

    quote_info = quotes.get(
        pair,
        {
            "bid": market_state["prices"].get(pair, 1.0),
            "ask": market_state["prices"].get(pair, 1.0),
            "mid": market_state["prices"].get(pair, 1.0),
            "spread_pips": 0.0,
        },
    )
    regime_info = market_state["regimes"].get(pair, {})
    thesis = analyst_agent.generate_thesis(pair, market_state, snapshot)
    risk_eval = risk_agent.evaluate_risk(
        thesis, snapshot, quote_info, regime_info, session_window
    )
    corr_eval = corr_guard.evaluate_correlation(
        pair=pair,
        action=thesis.get("action", "HOLD"),
        proposed_risk_usd=float(risk_eval.get("risk_budget_usd", 0.0)),
        equity_usd=float(snapshot.get("equity_usd", 10000.0)),
    )
    pm_eval = pm_agent.evaluate_allocation(
        thesis, risk_eval, regime_info, corr_eval
    )
    debate = debate_node.resolve(pair, thesis, risk_eval, pm_eval, corr_eval)
    exec_out = executor_agent.execute(thesis, risk_eval, debate, regime_info)

    if broker is not None and not is_shadow:
      avg_slip = (
          round(statistics.mean(broker.slippage_samples_pips), 2)
          if broker.slippage_samples_pips
          else 0.0
      )
      memory.module_telemetry["executor"] = {
          "last_order_latency_ms": broker.last_order_latency_ms,
          "failed_orders_count": broker.failed_orders_count,
          "avg_slippage_pips": avg_slip,
      }

    print(
        f"[{tag} {pair}] Regime={regime_info.get('regime')}"
        f" (4H={regime_info.get('bias_4h')}/1H={regime_info.get('bias_1h')}) |"
        f" Action={thesis['action']} ({thesis['confidence']}) |"
        f" Consensus={debate['consensus']} -> {exec_out['status']}",
        flush=True,
    )
    memory.save(store, stage=f"POST_{pair}")

  now_et = datetime.now(ZoneInfo("America/New_York"))
  if not SHUTDOWN_EVENT.is_set() and now_et.hour == 16 and now_et.minute >= 45:
    eod_review = professor_agent.run_eod_evaluation()
    if not is_shadow:
      final_snap = pm_agent.get_snapshot(market_state["prices"], quotes=quotes)
      metrics = RiskAdjustedMetricsEngine.compute_metrics(memory)
      self_audit = AgentSelfAuditOrchestrator(rotator, memory, store)
      recommendations = self_audit.generate_recommendations(
          metrics, shadow_equity=shadow_equity_ref
      )
      discord_reporter = DiscordEODReporter()
      discord_reporter.send_daily_report(
          memory=memory,
          snapshot=final_snap,
          metrics=metrics,
          eod_review=eod_review,
          recommendations=recommendations,
          shadow_equity=shadow_equity_ref,
      )
    memory.save(store, stage="POST_EOD_PROFESSOR_AND_DISCORD")

  return memory


def monitor_open_positions_fast(
    store: DecentralizedStateStore,
    pairs: List[str],
    last_regimes: Dict[str, Dict[str, Any]],
    last_prices: Dict[str, float],
    broker: Optional[LiveBrokerConnector] = None,
    is_shadow: bool = False,
) -> int:
  if SHUTDOWN_EVENT.is_set():
    return 0
  tag = "SHADOW" if is_shadow else "LIVE"
  memory = EcosystemMemory.load(store)
  if not memory.portfolio.positions:
    return 0

  quotes: Dict[str, Dict[str, float]] = {}
  live_prices = dict(last_prices)

  if not is_shadow and broker is not None:
    try:
      quotes = broker.get_live_quotes(pairs)
      for p, q in quotes.items():
        live_prices[p] = q["mid"]
    except Exception as exc:
      print(f"[{tag} FastMonitor Quote Warning] {exc}", flush=True)
  elif yf is not None:
    for pos in memory.portfolio.positions:
      pair = pos["pair"]
      try:
        hist = yf.Ticker(pair).history(period="1d", interval="1m")
        if hist is not None and not hist.empty:
          px = round(float(hist["Close"].iloc[-1]), 5)
          live_prices[pair] = px
          quotes[pair] = {"bid": px, "ask": px, "mid": px, "spread_pips": 0.0}
      except Exception:
        pass

  attribution = AlphaAttributionEngine(memory)
  reconcile_with_oanda_ledger(
      memory, attribution, broker, live_prices, is_shadow=is_shadow
  )
  trade_mgr = DynamicTradeManager(
      memory, attribution, broker=broker, is_shadow=is_shadow
  )
  events = trade_mgr.manage_open_positions(
      live_prices, last_regimes, quotes=quotes
  )
  if events:
    print(f"[{tag} FastTradeMgr] Events: {json.dumps(events)}", flush=True)
  memory.save(store, stage="FAST_POSITION_MONITOR")
  return len(memory.portfolio.positions)


def is_forex_market_closed() -> bool:
  now_et = datetime.now(ZoneInfo("America/New_York"))
  weekday, hour = now_et.weekday(), now_et.hour
  return (
      (weekday == 4 and hour >= 17)
      or (weekday == 5)
      or (weekday == 6 and hour < 17)
  )


_CLEANUP_LOCK = threading.Lock()
_CLEANUP_DONE = False


def _close_resources_safely(
    broker: Optional[LiveBrokerConnector],
    live_store: DecentralizedStateStore,
    shadow_store: DecentralizedStateStore,
) -> None:
  global _CLEANUP_DONE
  with _CLEANUP_LOCK:
    if _CLEANUP_DONE:
      return
    _CLEANUP_DONE = True

  if (
      broker is not None
      and os.environ.get("FLATTEN_ON_SHUTDOWN", "false").lower() == "true"
  ):
    try:
      broker.close_all_positions()
    except Exception as exc:
      print(f"[Shutdown Flatten Warning] {exc}", flush=True)

  if broker is not None:
    try:
      broker.close_session()
    except Exception as exc:
      print(f"[Shutdown Broker Close Warning] {exc}", flush=True)

  for store_name, st in (("live", live_store), ("shadow", shadow_store)):
    try:
      st.close_connections()
    except Exception as exc:
      print(f"[Shutdown {store_name} Store Warning] {exc}", flush=True)


def _register_shutdown_handler(
    broker: Optional[LiveBrokerConnector],
    live_store: DecentralizedStateStore,
    shadow_store: DecentralizedStateStore,
) -> None:
  def _handle_signal(signum, frame):
    if SHUTDOWN_EVENT.is_set():
      return
    SHUTDOWN_EVENT.set()
    print(
        f"[Shutdown] Signal {signum} received — stopping loops and cleaning up...",
        flush=True,
    )
    threading.Thread(
        target=_close_resources_safely,
        args=(broker, live_store, shadow_store),
        daemon=True,
    ).start()

  signal.signal(signal.SIGTERM, _handle_signal)
  signal.signal(signal.SIGINT, _handle_signal)


if __name__ == "__main__":
  print(
      f"[{BUILD_TAG}] Booting Main-Wolly-Street Multi-Agent FX Engine..."
      f" (redis={redis is not None}, feedparser={feedparser is not None},"
      f" yfinance={yf is not None})",
      flush=True,
  )

  live_store = DecentralizedStateStore(namespace="live", fallback_file=MEMORY_FILE)
  shadow_store = DecentralizedStateStore(
      namespace="shadow", fallback_file=SHADOW_MEMORY_FILE
  )

  oanda_key = _clean_secret(os.environ.get("OANDA_API_KEY"))
  oanda_account = _clean_secret(os.environ.get("OANDA_ACCOUNT_ID"))
  active_broker = None
  if oanda_key and oanda_account:
    active_broker = LiveBrokerConnector(
        api_key=oanda_key,
        account_id=oanda_account,
        base_url=_clean_secret(os.environ.get("OANDA_BASE_URL"))
        or "[https://api-fxpractice.oanda.com](https://api-fxpractice.oanda.com)",
    )
    print("[Broker] Live OANDA v20 connector active.", flush=True)

  _register_shutdown_handler(active_broker, live_store, shadow_store)
  key_rotator = get_gemini_rotator()
  target_pairs = ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
  cycle_num = 1

  while not SHUTDOWN_EVENT.is_set():
    try:
      live_store.publish_heartbeat(
          liveness=True,
          readiness=True,
          cycle_stage="LOOP_TICK",
          max_expected_delay_sec=300,
      )

      if is_forex_market_closed():
        print(
            "[Market Closed] Weekend pause active. Sleeping 30m...", flush=True
        )
        live_store.publish_heartbeat(
            liveness=True,
            readiness=True,
            cycle_stage="WEEKEND_SLEEP",
            max_expected_delay_sec=1920,
        )
        _interruptible_sleep(1800)
        continue

      print(f"\n================ CYCLE {cycle_num} ================", flush=True)
      researcher = ResearcherAgent(
          RegimeClassificationModule(),
          ExogenousNewsSentimentEngine(key_rotator),
          broker=active_broker,
      )

      live_store.publish_heartbeat(
          liveness=True,
          readiness=True,
          cycle_stage="RESEARCHING",
          max_expected_delay_sec=300,
      )
      shared_market_state = researcher.gather_market_state(target_pairs)
      if SHUTDOWN_EVENT.is_set():
        break

      shadow_mem = run_agent_graph_cycle(
          rotator=key_rotator,
          store=shadow_store,
          market_state=shared_market_state,
          pairs=target_pairs,
          broker=None,
          is_shadow=True,
      )
      if SHUTDOWN_EVENT.is_set():
        break

      live_mem = run_agent_graph_cycle(
          rotator=key_rotator,
          store=live_store,
          market_state=shared_market_state,
          pairs=target_pairs,
          broker=active_broker,
          is_shadow=False,
          shadow_equity_ref=shadow_mem.portfolio.equity_usd,
      )
      if SHUTDOWN_EVENT.is_set():
        break

      print(
          f"[Benchmark] Live Equity=${live_mem.portfolio.equity_usd} vs"
          f" Shadow Control Equity=${shadow_mem.portfolio.equity_usd}",
          flush=True,
      )

      elapsed = 0
      while elapsed < FULL_DEBATE_INTERVAL_SEC and not SHUTDOWN_EVENT.is_set():
        if is_forex_market_closed():
          break

        live_open = len(live_mem.portfolio.positions)
        shadow_open = len(shadow_mem.portfolio.positions)
        has_open = (live_open + shadow_open) > 0
        sleep_step = (
            FAST_MONITOR_INTERVAL_SEC if has_open else FULL_DEBATE_INTERVAL_SEC
        )

        live_store.publish_heartbeat(
            liveness=True,
            readiness=True,
            cycle_stage="FAST_MONITOR_SLEEP" if has_open else "SLEEPING",
            open_positions_count=live_open,
            max_expected_delay_sec=sleep_step + 120,
        )
        _interruptible_sleep(sleep_step)
        elapsed += sleep_step

        if (
            not SHUTDOWN_EVENT.is_set()
            and elapsed < FULL_DEBATE_INTERVAL_SEC
            and has_open
        ):
          if live_open > 0:
            monitor_open_positions_fast(
                store=live_store,
                pairs=target_pairs,
                last_regimes=shared_market_state["regimes"],
                last_prices=shared_market_state["prices"],
                broker=active_broker,
                is_shadow=False,
            )
            live_mem = EcosystemMemory.load(live_store)
          if shadow_open > 0:
            monitor_open_positions_fast(
                store=shadow_store,
                pairs=target_pairs,
                last_regimes=shared_market_state["regimes"],
                last_prices=shared_market_state["prices"],
                broker=None,
                is_shadow=True,
            )
            shadow_mem = EcosystemMemory.load(shadow_store)

      cycle_num += 1

    except Exception as exc:
      if SHUTDOWN_EVENT.is_set():
        break
      live_store.publish_heartbeat(
          liveness=True,
          readiness=False,
          cycle_stage="ERROR_RECOVERY",
          max_expected_delay_sec=180,
      )
      print(f"[Worker Error] {exc} — retrying in 60s...", flush=True)
      _interruptible_sleep(60)

  _close_resources_safely(active_broker, live_store, shadow_store)
  print("[Shutdown] main.py exited cleanly.", flush=True)
