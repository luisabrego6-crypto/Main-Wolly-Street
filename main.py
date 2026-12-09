from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
import random
import signal
import time
from typing import Any, Dict, List, Optional, Tuple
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

BUILD_TAG = "WALLY-STREET-RAILWAY-V10"


# ==============================================================================
# 1. MULTI-KEY CLIENT POOL & MODEL CONFIGURATION (429/503 KEY ROTATION)
# ==============================================================================
MODEL_CANDIDATES = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

_DISCOVERED_MODELS: Optional[List[str]] = None


def utc_now() -> str:
  return datetime.now(timezone.utc).isoformat()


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
          and "lite" not in short_name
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
# 3. DECENTRALIZED STATE SYNCHRONIZATION (REDIS + LOCAL FILE RECOVERY)
# ==============================================================================
DATA_DIR = "/app/data" if os.path.isdir("/app/data") else "."
MEMORY_FILE = os.path.join(DATA_DIR, "forex_ecosystem_memory.json")
SHADOW_MEMORY_FILE = os.path.join(DATA_DIR, "forex_shadow_memory.json")


class DecentralizedStateStore:
  """Persists state, snapshots, debate logs, and heartbeats to Redis with JSON fallback."""

  def __init__(
      self,
      namespace: str = "live",
      fallback_file: str = MEMORY_FILE,
  ) -> None:
    self.namespace = namespace
    self.fallback_file = fallback_file
    self.redis_url = _clean_secret(os.environ.get("REDIS_URL"))
    self.client = None

    if self.redis_url and redis is not None:
      try:
        self.client = redis.Redis.from_url(
            self.redis_url,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        self.client.ping()
        print(
            f"[StateStore:{self.namespace}] Connected to Redis.",
            flush=True,
        )
      except Exception as exc:
        print(
            f"[StateStore:{self.namespace}] Redis unavailable ({exc}) — using"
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
    checkpoint = {
        "saved_at": utc_now(),
        "stage": stage,
        "state": state_dict,
    }
    if self.client is not None:
      try:
        self.client.set(self._key("checkpoint"), json.dumps(checkpoint))
      except Exception as exc:
        print(f"[Checkpoint Warning] Redis save failed: {exc}", flush=True)

    try:
      with open(self.fallback_file, "w", encoding="utf-8") as f:
        json.dump(state_dict, f, indent=2)
    except Exception as exc:
      print(f"[Checkpoint Warning] Disk save failed: {exc}", flush=True)

  def load_state(self) -> Dict[str, Any]:
    if self.client is not None:
      try:
        raw = self.client.get(self._key("checkpoint"))
        if raw:
          parsed = json.loads(raw)
          if isinstance(parsed, dict) and "state" in parsed:
            print(
                f"[StateStore:{self.namespace}] Recovered state from Redis"
                f" checkpoint (stage={parsed.get('stage')}).",
                flush=True,
            )
            return parsed["state"]
      except Exception as exc:
        print(f"[StateStore:{self.namespace}] Redis load failed: {exc}", flush=True)

    if os.path.exists(self.fallback_file):
      try:
        with open(self.fallback_file, "r", encoding="utf-8") as f:
          return json.load(f)
      except Exception:
        pass
    return {}


# ==============================================================================
# 4. PORTFOLIO, POSITION & ALPHA ATTRIBUTION DATA MODELS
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
  daily_realized_pnl: float = 0.0
  last_eod_date: str = ""
  positions: List[Dict[str, Any]] = field(default_factory=list)
  trade_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class EcosystemMemory:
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
        daily_realized_pnl=float(p_data.get("daily_realized_pnl", 0.0)),
        last_eod_date=str(p_data.get("last_eod_date", "")),
        positions=list(p_data.get("positions", [])),
        trade_history=list(p_data.get("trade_history", [])),
    )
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
    }

  def save(self, store: DecentralizedStateStore, stage: str = "COMPLETE") -> None:
    store.save_checkpoint(stage, self.to_dict())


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
    lows = df["Low"].astype(float)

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

    return {
        "regime": regime,
        "strategy_mode": strategy_mode,
        "atr": round(atr_14, 5),
        "atr_pips": round(atr_14 / pip_size, 2),
        "trend_strength": round(trend_spread_atr, 3),
        "volatility_ratio": round(vol_ratio, 3),
    }


class ExogenousNewsSentimentEngine:
  """Parses real-time news to detect macro shocks and pause execution ahead of high-impact events."""

  SHOCK_KEYWORDS = (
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

  def __init__(self, rotator: GeminiKeyRotator) -> None:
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
  """Runs pre-trade price-path simulations using live ATR volatility to cap drawdown risk."""

  def __init__(self, num_paths: int = 300, horizon_bars: int = 16) -> None:
    self.num_paths = num_paths
    self.horizon_bars = horizon_bars

  def simulate_sizing_multiplier(
      self,
      spot_price: float,
      atr: float,
      side: str,
      stop_distance: float,
      take_profit_distance: float,
      max_tail_loss_prob: float = 0.62,
  ) -> Dict[str, Any]:
    rng = random.Random(42)
    sigma = max(atr / max(spot_price, 1e-6), 0.0005)
    stop_hits = 0
    tp_hits = 0
    terminal_returns: List[float] = []

    for _ in range(self.num_paths):
      price = spot_price
      hit_outcome = "OPEN"
      for _ in range(self.horizon_bars):
        shock = rng.gauss(0.0, sigma)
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
# 6. ALPHA ATTRIBUTION ENGINE & THE PROFESSOR (OFFLINE EOD MENTOR)
# ==============================================================================
class AlphaAttributionEngine:
  """Tags trades with agent votes, logs losses to error_repository, and updates agent weights."""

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
    record = {
        "timestamp": utc_now(),
        "position_id": position.get("position_id"),
        "pair": position.get("pair"),
        "side": position.get("side"),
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
          "regime": position.get("regime_at_entry"),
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
  """Offline EOD mentor that audits trade logs, error repository, updates rules, and refines prompts."""

  def __init__(self, rotator: GeminiKeyRotator, memory: EcosystemMemory) -> None:
    self.rotator = rotator
    self.memory = memory

  def run_eod_evaluation(self) -> Dict[str, Any]:
    today_str = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    if self.memory.portfolio.last_eod_date == today_str:
      return {"status": "ALREADY_RAN_TODAY"}

    recent_trades = self.memory.portfolio.trade_history[-20:]
    recent_debates = self.memory.debate_logs[-10:]
    recent_errors = self.memory.error_repository[-10:]
    prompt = f"""
You are The Professor, the offline EOD quantitative mentor for an autonomous multi-agent Forex system.
Review today's closed/open trade history, loss repository, agent weights, and debate logs:
- Agent Weights: {json.dumps(self.memory.agent_weights)}
- Recent Trades: {json.dumps(recent_trades)}
- Recent Losses (Error Repository): {json.dumps(recent_errors)}
- Recent Debates: {json.dumps(recent_debates)}
- Existing Rules: {json.dumps(self.memory.learned_rules)}

Perform an offline policy evaluation and return ONLY valid JSON:
- "new_learned_rule": string (1 concrete risk or entry rule to append, or "" if none needed)
- "analyst_prompt_addon": concise 1-sentence strategy refinement for the AnalystAgent
- "eod_summary": concise performance & drawdown review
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
            "analyst_prompt_addon": "Align entries strictly with the active market regime.",
            "eod_summary": "EOD audit completed.",
        },
    )

    new_rule = str(review.get("new_learned_rule", "")).strip()
    if new_rule and new_rule not in self.memory.learned_rules:
      self.memory.learned_rules.append(new_rule)

    addon = str(review.get("analyst_prompt_addon", "")).strip()
    if addon:
      self.memory.prompt_refinements["AnalystAgent"] = addon

    self.memory.portfolio.last_eod_date = today_str
    self.memory.portfolio.daily_realized_pnl = 0.0
    print(f"[Professor EOD Audit] {review.get('eod_summary')}", flush=True)
    return review


# ==============================================================================
# 7. LIVE BROKER CONNECTOR (OANDA V20 REST WITH BID/ASK PRICING)
# ==============================================================================
class LiveBrokerConnector:
  """OANDA v20 REST live pricing, execution & position management connector."""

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

  def _normalize_instrument(self, pair: str) -> str:
    cleaned = pair.strip().upper().replace("=X", "").replace("/", "_")
    if "_" not in cleaned and len(cleaned) == 6:
      cleaned = f"{cleaned[:3]}_{cleaned[3:]}"
    return cleaned

  def get_live_quotes(self, pairs: List[str]) -> Dict[str, Dict[str, float]]:
    """Fetches real-time OANDA bid, ask, mid, and spread_pips for all target pairs."""
    inst_to_pair = {self._normalize_instrument(p): p for p in pairs}
    instruments_csv = ",".join(inst_to_pair.keys())
    endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/pricing"
    resp = self.session.get(
        endpoint, params={"instruments": instruments_csv}, timeout=8
    )
    resp.raise_for_status()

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
      stop_loss: Optional[float] = None,
      take_profit: Optional[float] = None,
  ) -> Dict[str, Any]:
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
    resp = self.session.post(endpoint, json={"order": order_body}, timeout=10)
    resp.raise_for_status()
    return resp.json()

  def close_instrument_position(self, pair: str) -> Dict[str, Any]:
    instrument = self._normalize_instrument(pair)
    endpoint = (
        f"{self.base_url}/v3/accounts/{self.account_id}/positions/{instrument}/close"
    )
    # Check open side first so OANDA doesn't return 400 on an empty side
    open_endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/openPositions"
    open_resp = self.session.get(open_endpoint, timeout=10)
    open_resp.raise_for_status()
    close_body: Dict[str, str] = {}
    for pos in open_resp.json().get("positions", []):
      if pos.get("instrument") == instrument:
        if float(pos.get("long", {}).get("units", 0)) > 0:
          close_body["longUnits"] = "ALL"
        if float(pos.get("short", {}).get("units", 0)) < 0:
          close_body["shortUnits"] = "ALL"
        break

    if not close_body:
      return {"status": "NO_OPEN_POSITION", "instrument": instrument}

    resp = self.session.put(endpoint, json=close_body, timeout=10)
    resp.raise_for_status()
    return resp.json()

  def close_all_positions(self) -> List[Dict[str, Any]]:
    endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/openPositions"
    resp = self.session.get(endpoint, timeout=10)
    resp.raise_for_status()
    results = []
    for pos in resp.json().get("positions", []):
      inst = pos.get("instrument")
      if inst:
        results.append(self.close_instrument_position(inst))
    return results


# ==============================================================================
# 8. CORE EXECUTION & CONSENSUS DEBATE AGENTS
# ==============================================================================
class ResearcherAgent:
  """Gathers OANDA live bid/ask quotes, OHLC regime classification, and macro news."""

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

  def _fetch_single_feed(
      self, name_url: Tuple[str, str]
  ) -> List[Dict[str, str]]:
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
        with urllib.request.urlopen(req, timeout=8) as resp:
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

  def gather_market_state(self, pairs: List[str]) -> Dict[str, Any]:
    prices: Dict[str, float] = {}
    quotes: Dict[str, Dict[str, float]] = {}
    regimes: Dict[str, Dict[str, Any]] = {}
    fallback_rates = {
        "EURUSD=X": 1.0850,
        "GBPUSD=X": 1.2750,
        "USDJPY=X": 151.20,
    }

    # 1. Fetch live OANDA bid/ask quotes first when broker is active
    if self.broker is not None:
      try:
        quotes = self.broker.get_live_quotes(pairs)
      except Exception as exc:
        print(f"[OANDA Pricing Warning] {exc} — falling back to yfinance.", flush=True)

    # 2. Fetch OHLC bars for regime & ATR classification + populate prices
    for pair in pairs:
      df = None
      if yf is not None:
        try:
          df = yf.Ticker(pair).history(period="5d", interval="1h")
        except Exception:
          df = None

      if pair in quotes:
        prices[pair] = quotes[pair]["mid"]
      elif df is not None and not df.empty:
        prices[pair] = round(float(df["Close"].iloc[-1]), 5)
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

      regimes[pair] = self.regime_engine.classify(pair, df)

    headlines: List[Dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
      for batch in pool.map(self._fetch_single_feed, self.feeds.items()):
        headlines.extend(batch)

    if not headlines:
      headlines = [
          {
              "source": "FallbackFeed",
              "title": "FX session liquidity normal across major pairs",
              "published": "",
          }
      ]

    shock_status = self.sentiment_engine.evaluate_shock_filter(headlines)

    return {
        "timestamp_utc": utc_now(),
        "prices": prices,
        "quotes": quotes,
        "regimes": regimes,
        "headlines": headlines[:25],
        "shock_filter": shock_status,
    }


class AnalystAgent:
  """Evaluates technical regime, live spread, past pair outcomes & macro context."""

  def __init__(self, rotator: GeminiKeyRotator, memory: EcosystemMemory) -> None:
    self.rotator = rotator
    self.memory = memory

  def generate_thesis(
      self,
      pair: str,
      market_state: Dict[str, Any],
      portfolio_snapshot: Dict[str, Any],
  ) -> Dict[str, Any]:
    regime_info = market_state["regimes"].get(pair, {})
    quote_info = market_state.get("quotes", {}).get(pair, {})
    rules_text = (
        "\n".join(f"- {r}" for r in self.memory.learned_rules)
        or "- Follow regime alignment strictly."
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
Market Regime & Strategy Mode: {json.dumps(regime_info)}
Macro Sentiment: {json.dumps(market_state.get("shock_filter", {}))}
Headlines: {json.dumps(market_state.get("headlines", [])[:12])}
Portfolio: {json.dumps(portfolio_snapshot)}
Recent Closed Outcomes on {pair}: {json.dumps(pair_history)}
Learned Rules:
{rules_text}
Professor Refinement: {refinement}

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
        "thesis": "Insufficient conviction; holding.",
    }
    parsed = parse_json_safe(raw, fallback)
    parsed["pair"] = pair
    if parsed.get("action") not in ("BUY", "SELL", "HOLD"):
      parsed["action"] = "HOLD"
    return parsed


class RiskManagerAgent:
  """Evaluates drawdown limits, spread costs, Monte Carlo tail-risk paths, and position sizing."""

  def __init__(
      self,
      memory: EcosystemMemory,
      monte_carlo: MonteCarloSimulator,
      max_open_positions: int = 3,
      max_risk_pct: float = 1.0,
      max_drawdown_pct: float = 8.0,
  ) -> None:
    self.memory = memory
    self.monte_carlo = monte_carlo
    self.max_open_positions = max_open_positions
    self.max_risk_pct = max_risk_pct
    self.max_drawdown_pct = max_drawdown_pct

  def evaluate_risk(
      self,
      thesis: Dict[str, Any],
      snapshot: Dict[str, Any],
      quote_info: Dict[str, float],
      regime_info: Dict[str, Any],
  ) -> Dict[str, Any]:
    if snapshot.get("drawdown_pct", 0.0) >= self.max_drawdown_pct:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": f"Drawdown circuit breaker ({snapshot['drawdown_pct']}%) active.",
      }

    action = thesis.get("action", "HOLD")
    if action == "HOLD":
      return {"vote": "REJECT", "units": 0.0, "reason": "Thesis is HOLD."}

    if len(self.memory.portfolio.positions) >= self.max_open_positions:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": f"Max open positions ({self.max_open_positions}) reached.",
      }

    confidence = float(thesis.get("confidence", 0.0))
    if confidence < 0.55:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": f"Confidence {confidence:.2f} below 0.55 minimum.",
      }

    spread_pips = float(quote_info.get("spread_pips", 0.0))
    if spread_pips > 4.0:
      return {
          "vote": "REJECT",
          "units": 0.0,
          "reason": f"Live spread {spread_pips} pips exceeds 4.0 pip safety cap.",
      }

    # BUY orders fill at the ASK; SELL orders fill at the BID
    entry_price = float(
        quote_info.get("ask") if action == "BUY" else quote_info.get("bid")
    )

    pip_size = 0.01 if "JPY" in thesis["pair"] else 0.0001
    stop_pips = max(float(thesis.get("stop_loss_pips", 25.0)), 8.0)
    tp_pips = max(float(thesis.get("take_profit_pips", 50.0)), 12.0)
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
              f"Monte Carlo rejected: stop-hit prob {mc_stats['stop_hit_prob']}"
              " exceeds tail threshold."
          ),
      }

    risk_budget_usd = snapshot["equity_usd"] * (self.max_risk_pct / 100.0)
    raw_units = (
        (risk_budget_usd / max(stop_distance, 1e-6))
        * confidence
        * mc_stats["size_multiplier"]
    )
    units = round(min(raw_units, snapshot["cash_usd"] * 0.15), 2)

    if units <= 0:
      return {"vote": "REJECT", "units": 0.0, "reason": "Zero calculated size."}

    return {
        "vote": "APPROVE",
        "units": units,
        "entry_price": entry_price,
        "stop_distance": stop_distance,
        "tp_distance": tp_distance,
        "monte_carlo": mc_stats,
        "reason": (
            f"Approved {units} units @ {entry_price} (MC"
            f" mult={mc_stats['size_multiplier']}, VaR95={mc_stats['var_95_pct']}%)."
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
    unrealized = 0.0
    for pos in p.positions:
      pair = pos["pair"]
      q = (quotes or {}).get(pair, {})
      # LONG positions close at BID; SHORT positions close at ASK
      if pos["side"] == "LONG":
        mark_price = float(q.get("bid", live_prices.get(pair, pos["entry_price"])))
        diff = mark_price - pos["entry_price"]
      else:
        mark_price = float(q.get("ask", live_prices.get(pair, pos["entry_price"])))
        diff = pos["entry_price"] - mark_price
      unrealized += diff * pos["remaining_units"]

    p.equity_usd = round(p.cash_usd + unrealized, 2)
    if p.equity_usd > p.peak_equity_usd:
      p.peak_equity_usd = p.equity_usd

    drawdown_pct = 0.0
    if p.peak_equity_usd > 0:
      drawdown_pct = round(
          ((p.peak_equity_usd - p.equity_usd) / p.peak_equity_usd) * 100, 2
      )

    return {
        "cash_usd": round(p.cash_usd, 2),
        "equity_usd": p.equity_usd,
        "peak_equity_usd": round(p.peak_equity_usd, 2),
        "unrealized_pnl": round(unrealized, 2),
        "daily_realized_pnl": round(p.daily_realized_pnl, 2),
        "drawdown_pct": drawdown_pct,
        "open_positions": len(p.positions),
    }

  def evaluate_allocation(
      self,
      thesis: Dict[str, Any],
      risk_eval: Dict[str, Any],
      regime_info: Dict[str, Any],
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

    if risk_eval.get("vote") != "APPROVE":
      return {
          "vote": "REJECT",
          "reason": f"Deferring to RiskManager block: {risk_eval.get('reason')}",
      }

    return {
        "vote": "APPROVE",
        "reason": f"Capital allocation cleared for {pair}.",
    }


class ConsensusDebateNode:
  """Reconciles independent votes from Analyst, Risk Manager, and Portfolio Manager."""

  def __init__(self, rotator: GeminiKeyRotator, memory: EcosystemMemory) -> None:
    self.rotator = rotator
    self.memory = memory

  def resolve(
      self,
      pair: str,
      thesis: Dict[str, Any],
      risk_eval: Dict[str, Any],
      pm_eval: Dict[str, Any],
  ) -> Dict[str, Any]:
    analyst_vote = "APPROVE" if thesis.get("action") in ("BUY", "SELL") else "REJECT"
    risk_vote = risk_eval.get("vote", "REJECT")
    pm_vote = pm_eval.get("vote", "REJECT")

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
        "PortfolioManagerAgent": {
            "vote": pm_vote,
            "detail": pm_eval.get("reason", ""),
        },
    }

    if risk_vote == "REJECT" or pm_vote == "REJECT" or analyst_vote == "REJECT":
      consensus_status = "REJECTED"
      reconciliation_note = "Unanimous hold or safety veto upheld."
      if analyst_vote == "APPROVE" and (risk_vote == "REJECT" or pm_vote == "REJECT"):
        prompt = f"""
Reconcile this multi-agent trading debate for {pair} in 1 concise sentence:
- Analyst ({analyst_vote}): {thesis.get('thesis')}
- RiskManager ({risk_vote}): {risk_eval.get('reason')}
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
              f"Vetoed: {risk_eval.get('reason')} | {pm_eval.get('reason')}"
          )
    else:
      weighted_score = (
          weights.get("AnalystAgent", 1.0)
          + weights.get("RiskManagerAgent", 1.0)
          + weights.get("PortfolioManagerAgent", 1.0)
      )
      consensus_status = "APPROVED" if weighted_score >= 2.2 else "REJECTED"
      reconciliation_note = (
          f"3/3 Consensus reached (weighted_score={weighted_score:.2f})."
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
    events: List[Dict[str, Any]] = []
    remaining_positions: List[Dict[str, Any]] = []

    for pos in self.memory.portfolio.positions:
      pair = pos["pair"]
      side = pos["side"]
      q = (quotes or {}).get(pair, {})
      # Use real BID to exit/mark LONG trades, real ASK to exit/mark SHORT trades
      if side == "LONG":
        spot = float(q.get("bid", live_prices.get(pair, pos["entry_price"])))
      else:
        spot = float(q.get("ask", live_prices.get(pair, pos["entry_price"])))

      entry = float(pos["entry_price"])
      sl = float(pos["stop_loss"])
      tp = float(pos["take_profit"])
      units = float(pos["remaining_units"])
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
            (exit_price - entry) if side == "LONG" else (entry - exit_price)
        ) * units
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

        events.append(
            {"pair": pair, "event": reason, "pnl": total_trade_pnl}
        )
        continue

      unrealized_move = (spot - entry) if side == "LONG" else (entry - spot)
      if not pos.get("scaled_out", False) and unrealized_move >= (1.5 * atr):
        scale_units = round(units * 0.5, 2)
        if scale_units > 0:
          partial_pnl = unrealized_move * scale_units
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
  """Routes consensus-approved orders to live OANDA broker or virtual shadow book."""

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
    entry_price = float(risk_eval["entry_price"])
    stop_distance = float(risk_eval["stop_distance"])
    tp_distance = float(risk_eval["tp_distance"])
    units = float(risk_eval["units"])
    decimals = 3 if "JPY" in pair else 5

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

    broker_response = None
    if not self.is_shadow and self.broker is not None:
      broker_response = self.broker.execute_order(
          pair=pair,
          side=side,
          units=units,
          stop_loss=stop_loss,
          take_profit=take_profit,
      )
      # Record exact OANDA fill price if available
      fill_tx = broker_response.get("orderFillTransaction", {})
      if fill_tx.get("price"):
        entry_price = round(float(fill_tx["price"]), decimals)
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

    pos_id = f"{'SHD' if self.is_shadow else 'LIVE'}-{pair}-{int(time.time())}"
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
# 10. MULTI-AGENT STATE GRAPH & SHADOW MODE ORCHESTRATOR
# ==============================================================================
def run_agent_graph_cycle(
    rotator: GeminiKeyRotator,
    store: DecentralizedStateStore,
    market_state: Dict[str, Any],
    pairs: List[str],
    broker: Optional[LiveBrokerConnector] = None,
    is_shadow: bool = False,
) -> EcosystemMemory:
  tag = "SHADOW" if is_shadow else "LIVE"
  memory = EcosystemMemory.load(store)
  attribution = AlphaAttributionEngine(memory)
  trade_mgr = DynamicTradeManager(
      memory, attribution, broker=broker, is_shadow=is_shadow
  )
  pm_agent = PortfolioManagerAgent(memory)
  analyst_agent = AnalystAgent(rotator, memory)
  risk_agent = RiskManagerAgent(memory, MonteCarloSimulator())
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
  if shock.get("pause_execution"):
    print(
        f"[{tag} ShockFilter PAUSED] {shock.get('reason')} — skipping new entries.",
        flush=True,
    )
    memory.save(store, stage="SHOCK_PAUSED")
    return memory

  initial_snapshot = pm_agent.get_snapshot(
      market_state["prices"], quotes=quotes
  )
  print(f"[{tag} Portfolio] {json.dumps(initial_snapshot)}", flush=True)

  for pair in pairs:
    # Refresh snapshot each pair iteration so open_positions and cash stay current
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
        thesis, snapshot, quote_info, regime_info
    )
    pm_eval = pm_agent.evaluate_allocation(thesis, risk_eval, regime_info)
    debate = debate_node.resolve(pair, thesis, risk_eval, pm_eval)
    exec_out = executor_agent.execute(thesis, risk_eval, debate, regime_info)

    print(
        f"[{tag} {pair}] Regime={regime_info.get('regime')} |"
        f" Action={thesis['action']} ({thesis['confidence']}) |"
        f" Consensus={debate['consensus']} -> {exec_out['status']}",
        flush=True,
    )
    memory.save(store, stage=f"POST_{pair}")

  now_et = datetime.now(ZoneInfo("America/New_York"))
  if now_et.hour == 16 and now_et.minute >= 45:
    professor_agent.run_eod_evaluation()
    memory.save(store, stage="POST_EOD_PROFESSOR")

  return memory


def is_forex_market_closed() -> bool:
  now_et = datetime.now(ZoneInfo("America/New_York"))
  weekday, hour = now_et.weekday(), now_et.hour
  return (
      (weekday == 4 and hour >= 17)
      or (weekday == 5)
      or (weekday == 6 and hour < 17)
  )


def _register_shutdown_handler(
    broker: Optional[LiveBrokerConnector],
    store: DecentralizedStateStore,
) -> None:
  def _handle_sigterm(signum, frame):
    print(f"[Shutdown] Signal {signum} received — updating heartbeat...", flush=True)
    store.publish_heartbeat(
        liveness=False, readiness=False, cycle_stage="SHUTTING_DOWN"
    )
    if (
        broker is not None
        and os.environ.get("FLATTEN_ON_SHUTDOWN", "false").lower() == "true"
    ):
      try:
        print(
            "[Shutdown] FLATTEN_ON_SHUTDOWN=true — closing all OANDA positions...",
            flush=True,
        )
        broker.close_all_positions()
      except Exception as exc:
        print(
            f"[Shutdown Error] Failed to close OANDA positions: {exc}",
            flush=True,
        )
    raise SystemExit(0)

  signal.signal(signal.SIGTERM, _handle_sigterm)
  signal.signal(signal.SIGINT, _handle_sigterm)


if __name__ == "__main__":
  print(
      f"[{BUILD_TAG}] Booting Autonomous Multi-Agent FX Engine..."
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

  _register_shutdown_handler(active_broker, live_store)
  key_rotator = get_gemini_rotator()
  target_pairs = ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
  cycle_num = 1

  while True:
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
        time.sleep(1800)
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

      live_mem = run_agent_graph_cycle(
          rotator=key_rotator,
          store=live_store,
          market_state=shared_market_state,
          pairs=target_pairs,
          broker=active_broker,
          is_shadow=False,
      )

      shadow_mem = run_agent_graph_cycle(
          rotator=key_rotator,
          store=shadow_store,
          market_state=shared_market_state,
          pairs=target_pairs,
          broker=None,
          is_shadow=True,
      )

      print(
          f"[Benchmark] Live Equity=${live_mem.portfolio.equity_usd} vs"
          f" Shadow Control Equity=${shadow_mem.portfolio.equity_usd}",
          flush=True,
      )

      live_store.publish_heartbeat(
          liveness=True,
          readiness=True,
          cycle_stage="SLEEPING",
          open_positions_count=len(live_mem.portfolio.positions),
          max_expected_delay_sec=1020,
      )
      cycle_num += 1
      time.sleep(900)

    except SystemExit:
      raise
    except Exception as exc:
      live_store.publish_heartbeat(
          liveness=True,
          readiness=False,
          cycle_stage="ERROR_RECOVERY",
          max_expected_delay_sec=180,
      )
      print(f"[Worker Error] {exc} — retrying in 60s...", flush=True)
      time.sleep(60)
