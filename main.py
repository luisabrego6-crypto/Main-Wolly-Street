import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import os
import threading
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional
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

from google import genai
from google.genai import types
import pandas as pd
import requests

BUILD_TAG = "WALLY-STREET-RAILWAY-V3"


# ==============================================================================
# 1. CLIENT & MODEL CONFIGURATION (RAILWAY ENVIRONMENT VARIABLES)
# ==============================================================================
MODEL_CANDIDATES = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
]


def get_gemini_client() -> genai.Client:
  """Initializes the google-genai client from Railway environment variables."""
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
  """Calls Gemini with automatic model fallback and clean error handling."""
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
  """Parses JSON even if wrapped in markdown fences."""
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
# 2. THE 40-SOURCE INSTITUTIONAL WATCHLIST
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
# 3. ASYNC STATE MANAGER & PUB/SUB MEMORY BUS
# ==============================================================================
def utc_now() -> str:
  return datetime.now(timezone.utc).isoformat()


@dataclass
class Message:
  topic: str
  sender: str
  payload: Dict[str, Any]
  version: int
  timestamp: str = field(default_factory=utc_now)


class StateManager:
  """Async-safe shared state store with version tracking."""

  def __init__(self, initial_state: Optional[Dict[str, Any]] = None) -> None:
    self._lock = asyncio.Lock()
    self._state: Dict[str, Any] = (
        copy.deepcopy(initial_state) if initial_state else {}
    )
    self._version: int = 0

  async def update(self, key: str, value: Any) -> int:
    async with self._lock:
      self._state[key] = copy.deepcopy(value)
      self._version += 1
      return self._version

  async def update_nested(self, path: List[str], value: Any) -> int:
    if not path:
      raise ValueError("path must contain at least one key.")
    async with self._lock:
      cursor = self._state
      for part in path[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
          cursor[part] = {}
        cursor = cursor[part]
      cursor[path[-1]] = copy.deepcopy(value)
      self._version += 1
      return self._version

  async def get(self, key: Optional[str] = None) -> Any:
    async with self._lock:
      if key is None:
        return copy.deepcopy(self._state)
      return copy.deepcopy(self._state.get(key))

  async def get_version(self) -> int:
    async with self._lock:
      return self._version


SubscriberCallback = Callable[[Message], Coroutine[Any, Any, None]]


class MemoryBus:
  """Pub/sub event bus that tags every message with the current state version."""

  def __init__(self, state_manager: StateManager) -> None:
    self._state_manager = state_manager
    self._subscribers: Dict[str, List[SubscriberCallback]] = defaultdict(list)
    self._event_log: List[Message] = []

  def subscribe(self, topic: str, callback: SubscriberCallback) -> None:
    if callback not in self._subscribers[topic]:
      self._subscribers[topic].append(callback)

  async def publish(
      self, topic: str, sender: str, payload: Dict[str, Any]
  ) -> Message:
    version = await self._state_manager.get_version()
    msg = Message(
        topic=topic,
        sender=sender,
        payload=copy.deepcopy(payload),
        version=version,
    )
    self._event_log.append(msg)

    callbacks = list(self._subscribers.get(topic, [])) + list(
        self._subscribers.get("*", [])
    )
    if callbacks:
      await asyncio.gather(*(cb(msg) for cb in callbacks))
    return msg

  def get_log(self) -> List[Message]:
    return list(self._event_log)


# ==============================================================================
# 4. SHARED PERSISTENT MEMORY & PORTFOLIO MODELS
# ==============================================================================
DATA_DIR = "/app/data" if os.path.isdir("/app/data") else "."
MEMORY_FILE = os.path.join(DATA_DIR, "forex_ecosystem_memory.json")


@dataclass
class Position:
  pair: str
  side: str
  units: float
  entry_price: float
  stop_loss: float
  take_profit: float
  opened_at: str


@dataclass
class PortfolioState:
  cash_usd: float = 10000.0
  equity_usd: float = 10000.0
  peak_equity_usd: float = 10000.0
  daily_realized_pnl: float = 0.0
  positions: List[Dict[str, Any]] = field(default_factory=list)
  trade_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class EcosystemMemory:
  portfolio: PortfolioState = field(default_factory=PortfolioState)
  learned_rules: List[str] = field(default_factory=list)
  error_repository: List[Dict[str, Any]] = field(default_factory=list)
  mentorship_queue: List[Dict[str, Any]] = field(default_factory=list)
  sandbox_results: List[Dict[str, Any]] = field(default_factory=list)

  @classmethod
  def load(cls, path: str = MEMORY_FILE) -> "EcosystemMemory":
    if not os.path.exists(path):
      return cls()
    try:
      with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
      portfolio_data = data.get("portfolio", {})
      portfolio = PortfolioState(
          cash_usd=float(portfolio_data.get("cash_usd", 10000.0)),
          equity_usd=float(portfolio_data.get("equity_usd", 10000.0)),
          peak_equity_usd=float(portfolio_data.get("peak_equity_usd", 10000.0)),
          daily_realized_pnl=float(
              portfolio_data.get("daily_realized_pnl", 0.0)
          ),
          positions=list(portfolio_data.get("positions", [])),
          trade_history=list(portfolio_data.get("trade_history", [])),
      )
      return cls(
          portfolio=portfolio,
          learned_rules=list(data.get("learned_rules", [])),
          error_repository=list(data.get("error_repository", [])),
          mentorship_queue=list(data.get("mentorship_queue", [])),
          sandbox_results=list(data.get("sandbox_results", [])),
      )
    except Exception:
      return cls()

  def save(self, path: str = MEMORY_FILE) -> None:
    payload = {
        "portfolio": asdict(self.portfolio),
        "learned_rules": self.learned_rules,
        "error_repository": self.error_repository,
        "mentorship_queue": self.mentorship_queue,
        "sandbox_results": self.sandbox_results,
    }
    with open(path, "w", encoding="utf-8") as f:
      json.dump(payload, f, indent=2)


# ==============================================================================
# 5. CORE TRADING AGENTS
# ==============================================================================
class PortfolioAgent:
  """Tracks account equity, open positions, exposure, and drawdown."""

  def __init__(self, memory: EcosystemMemory):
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
      unrealized += diff * pos["units"]

    p.equity_usd = round(p.cash_usd + unrealized, 2)
    if p.equity_usd > p.peak_equity_usd:
      p.peak_equity_usd = p.equity_usd

    drawdown_pct = 0.0
    if p.peak_equity_usd > 0:
      drawdown_pct = round(
          ((p.peak_equity_usd - p.equity_usd) / p.peak_equity_usd) *
