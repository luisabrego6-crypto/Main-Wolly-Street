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

BUILD_TAG = "WALLY-STREET-RAILWAY-V4-INSTITUTIONAL"


# ==============================================================================
# 1. CLIENT & MODEL CONFIGURATION
# ==============================================================================
MODEL_CANDIDATES = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]


def utc_now() -> str:
  return datetime.now(timezone.utc).isoformat()


def get_gemini_client() -> genai.Client:
  api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
  if not api_key:
    raise RuntimeError(
        "Missing GOOGLE_API_KEY or GEMINI_API_KEY in Railway Variables."
    )
  return genai.Client(api_key=api_key)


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
    self.redis_url = os.environ.get("REDIS_URL", "").strip()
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
        "sentiment
