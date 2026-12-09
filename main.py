import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
import random
import threading
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple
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

BUILD_TAG = "WALLY-STREET-RAILWAY-V5-KEYFIX"

print("=== ENV DEBUG ===", flush=True)
print("GOOGLE_API_KEY present:", bool(os.getenv("GOOGLE_API_KEY")), flush=True)
print("GEMINI_API_KEY present:", bool(os.getenv("GEMINI_API_KEY")), flush=True)
print("Available env keys:", sorted(os.environ.keys()), flush=True)
print("=================", flush=True)


# ==============================================================================
# 1. CLIENT & MODEL CONFIGURATION (AUTO-DETECTS RAILWAY ENV VARIABLES)
# ==============================================================================
MODEL_CANDIDATES = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]


def utc_now() -> str:
  return datetime.now(timezone.utc).isoformat()


def _clean_secret(val: Optional[str]) -> str:
  if not val:
    return ""
  return val.strip().strip('"').strip("'").strip()


def get_gemini_client() -> genai.Client:
  """Resolves the Gemini API key across standard and custom Railway variable names."""
  preferred_names = [
      "GOOGLE_API_KEY",
      "GEMINI_API_KEY",
      "GOOGLE_GEMINI_API_KEY",
      "GENAI_API_KEY",
      "API_KEY",
  ]
  for name in preferred_names:
    cleaned = _clean_secret(os.environ.get(name))
    if cleaned:
      return genai.Client(api_key=cleaned)

  # Fallback scan: match any env var containing GEMINI/GOOGLE + KEY or a value starting with AIza
  for env_name, env_val in os.environ.items():
    cleaned = _clean_secret(env_val)
    upper_name = env_name.upper().strip()
    if cleaned.startswith("AIza") or (
        ("GEMINI" in upper_name or "GOOGLE" in upper_name)
        and "KEY" in upper_name
        and cleaned
    ):
      print(f"[Auth] Loaded Gemini key from variable '{env_name}'.", flush=True)
      return genai.Client(api_key=cleaned)

  visible_vars = sorted(
      [k for k in os.environ.keys() if not k.startswith("RAILWAY_")]
  )
  raise RuntimeError(
      "Missing Gemini API key in container environment. Visible non-system"
      f" variables: {visible_vars}. Add GOOGLE_API_KEY directly to this"
      " service's Variables tab and click Deploy."
  )


def generate_with_fallback(
    client: genai.Client,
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
  last_error: Optional[Exception] = None
  for model_name in MODEL_CANDIDATES:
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
      print(f"[Fallback warning] {model_name} failed: {exc}", flush=True)
      continue
  raise RuntimeError(
      f"All Gemini model attempts failed. Last error: {last_error}"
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
  ) -> None:
    payload = {
        "timestamp_unix": time.time(),
        "timestamp_utc": utc_now(),
        "liveness": liveness,
        "readiness": readiness,
        "cycle_stage": cycle_stage,
        "open_positions": open_positions_count,
        "build_tag": BUILD_TAG,
    }
    if self.client is not None:
      try:
        self.client.set(self._key("heartbeat"), json.dumps(payload), ex=180)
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

  def __init__(self, client: genai.Client) -> None:
    self.client = client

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
        client=self.client,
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
  """Tags trades with agent votes and updates agent weights based on realized PnL."""

  def __init__(self, memory: EcosystemMemory) -> None:
    self.memory = memory

  def record_closed_trade(
      self,
      position: Dict[str, Any],
      exit_price: float,
      exit_reason: str,
      realized_pnl: float,
  ) -> None:
    attribution = position.get("agent_attribution", {})
    record = {
        "timestamp": utc_now(),
        "position_id": position.get("position_id"),
        "pair": position.get("pair"),
        "side": position.get("side"),
        "realized_pnl": round(realized_pnl, 2),
        "exit_reason": exit_reason,
        "votes": attribution,
    }
    self.memory.attribution_ledger.append(record)

    lr = 0.03
    outcome_sign = 1.0 if realized_pnl > 0 else -1.0
    for agent_name in ("AnalystAgent", "RiskManagerAgent", "PortfolioManagerAgent"):
      vote = attribution.get(agent_name, {}).get("vote", "ABSTAIN")
      current_w = self.memory.agent_weights.get(agent_name, 1.0)
      if vote == "APPROVE":
        updated_w = current_w + (lr * outcome_sign)
      elif vote == "REJECT" and realized_pnl < 0:
        updated_w = current_w + (lr * 0.5)
      else:
        updated_w = current_w
      self.memory.agent_weights[agent_name] = round(
          min(max(updated_w, 0.5), 1.75), 4
      )


class ProfessorAgent:
  """Offline EOD mentor that audits trade logs, updates rules, and refines agent prompts."""

  def __init__(self, client: genai.Client, memory: EcosystemMemory) -> None:
    self.client = client
    self.memory = memory

  def run_eod_evaluation(self) -> Dict[str, Any]:
    today_str = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    if self.memory.portfolio.last_eod_date == today_str:
      return {"status": "ALREADY_RAN_TODAY"}

    recent_trades = self.memory.portfolio.trade_history[-20:]
    recent_debates = self.memory.debate_logs[-10:]
    prompt = f"""
You are The Professor, the offline EOD quantitative mentor for an autonomous multi-agent Forex system.
Review today's closed/open trade history, agent weights, and debate logs:
- Agent Weights: {json.dumps(self.memory.agent_weights)}
- Recent Trades: {json.dumps(recent_trades)}
- Recent Debates: {json.dumps(recent_debates)}
- Existing Rules: {json.dumps(self.memory.learned_rules)}

Perform an offline policy evaluation and return ONLY valid JSON:
- "new_learned_rule": string (1 concrete risk or entry rule to append, or "" if none needed)
- "analyst_prompt_addon": concise 1-sentence strategy refinement for the AnalystAgent
- "eod_summary": concise performance & drawdown review
"""
    raw = generate_with_fallback(
        client=self.client,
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
# 7. CORE EXECUTION & CONSENSUS DEBATE AGENTS
# ==============================================================================
class ResearcherAgent:
  """Gathers OHLC market data, regime classification, technicals, and macro news."""

  def __init__(
      self,
      regime_engine: RegimeClassificationModule,
      sentiment_engine: ExogenousNewsSentimentEngine,
      feeds: Optional[Dict[str, str]] = None,
  ) -> None:
    self.regime_engine = regime_engine
    self.sentiment_engine = sentiment_engine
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
    regimes: Dict[str, Dict[str, Any]] = {}
    fallback_rates = {
        "EURUSD=X": 1.0850,
        "GBPUSD=X": 1.2750,
        "USDJPY=X": 151.20,
    }

    for pair in pairs:
      df = None
      if yf is not None:
        try:
          df = yf.Ticker(pair).history(period="5d", interval="1h")
        except Exception:
          df = None

      if df is not None and not df.empty:
        prices[pair] = round(float(df["Close"].iloc[-1]), 5)
      else:
        prices[pair] = fallback_rates.get(pair, 1.0)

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
        "regimes": regimes,
        "headlines": headlines[:25],
        "shock_filter": shock_status,
    }


class AnalystAgent:
  """Evaluates technical regime + macro context to generate a directional trade thesis."""

  def __init__(self, client: genai.Client, memory: EcosystemMemory) -> None:
    self.client = client
    self.memory = memory

  def generate_thesis(
      self,
      pair: str,
      market_state: Dict[str, Any],
      portfolio_snapshot: Dict[str, Any],
  ) -> Dict[str, Any]:
    regime_info = market_state["regimes"].get(pair, {})
    rules_text = (
        "\n".join(f"- {r}" for r in self.memory.learned_rules)
        or "- Follow regime alignment strictly."
    )
    refinement = self.memory.prompt_refinements.get("AnalystAgent", "")

    prompt = f"""
You are the Analyst Agent. Generate a trade thesis for {pair} and output ONLY valid JSON.
Spot Price: {market_state["prices"].get(pair)}
Market Regime & Strategy Mode: {json.dumps(regime_info)}
Macro Sentiment: {json.dumps(market_state.get("shock_filter", {}))}
Headlines: {json.dumps(market_state.get("headlines", [])[:12])}
Portfolio: {json.dumps(portfolio_snapshot)}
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
        client=self.client,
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
  """Evaluates drawdown limits, Monte Carlo tail-risk paths, and position sizing."""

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
      spot_price: float,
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

    pip_size = 0.01 if "JPY" in thesis["pair"] else 0.0001
    stop_pips = max(float(thesis.get("stop_loss_pips", 25.0)), 8.0)
    tp_pips = max(float(thesis.get("take_profit_pips", 50.0)), 12.0)
    stop_distance = stop_pips * pip_size
    tp_distance = tp_pips * pip_size
    side = "LONG" if action == "BUY" else "SHORT"

    mc_stats = self.monte_carlo.simulate_sizing_multiplier(
        spot_price=spot_price,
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
        "entry_price": spot_price,
        "stop_distance": stop_distance,
        "tp_distance": tp_distance,
        "monte_carlo": mc_stats,
        "reason": (
            f"Approved {units} units (MC mult={mc_stats['size_multiplier']},"
            f" VaR95={mc_stats['var_95_pct']}%)."
        ),
    }


class PortfolioManagerAgent:
  """Evaluates capital concentration, currency correlation, and casts final portfolio vote."""

  def __init__(self, memory: EcosystemMemory) -> None:
    self.memory = memory

  def get_snapshot(self, live_prices: Dict[str, float]) -> Dict[str, Any]:
    p = self.memory.portfolio
    unrealized = 0.0
    for pos in p.positions:
      pair = pos["pair"]
      price = live_prices.get(pair, pos["entry_price"])
      diff = (
          (price - pos["entry_price"])
          if pos["side"] == "LONG"
          else (pos["entry_price"] - price)
      )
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

  def __init__(self, client: genai.Client, memory: EcosystemMemory) -> None:
    self.client = client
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
        "AnalystAgent": {"vote": analyst_
