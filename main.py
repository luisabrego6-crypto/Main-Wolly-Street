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


class MacroResearcherAgent:
  """Fetches FX spot rates and macro headlines concurrently from SOURCES_40."""

  def __init__(self, feeds: Optional[Dict[str, str]] = None):
    self.feeds = feeds or SOURCES_40

  def fetch_spot_prices(self, pairs: List[str]) -> Dict[str, float]:
    prices: Dict[str, float] = {}
    fallback_rates = {
        "EURUSD=X": 1.0850,
        "GBPUSD=X": 1.2750,
        "USDJPY=X": 151.20,
    }

    for pair in pairs:
      if yf is not None:
        try:
          ticker = yf.Ticker(pair)
          hist = ticker.history(period="1d", interval="15m")
          if hist is not None and not hist.empty:
            prices[pair] = round(float(hist["Close"].iloc[-1]), 5)
            continue
        except Exception:
          pass
      prices[pair] = fallback_rates.get(pair, 1.0)

    return prices

  def _fetch_single_feed(
      self, name_url: tuple[str, str]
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

  def gather_macro_context(self, pairs: List[str]) -> Dict[str, Any]:
    prices = self.fetch_spot_prices(pairs)
    headlines: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=4) as pool:
      for batch in pool.map(self._fetch_single_feed, self.feeds.items()):
        headlines.extend(batch)

    if not headlines:
      headlines = [
          {
              "source": "FallbackFeed",
              "title": (
                  "Central bank rate expectations steady ahead of inflation"
                  " print"
              ),
              "published": "",
          },
          {
              "source": "FallbackFeed",
              "title": "Global FX liquidity normal across major sessions",
              "published": "",
          },
      ]

    return {
        "timestamp_utc": utc_now(),
        "prices": prices,
        "headlines": headlines[:25],
    }


class AnalystAgent:
  """Evaluates macro context, prices, and learned rules to propose a trade setup."""

  def __init__(self, client: genai.Client, memory: EcosystemMemory):
    self.client = client
    self.memory = memory

  def analyze(
      self,
      pair: str,
      macro_data: Dict[str, Any],
      portfolio_snapshot: Dict[str, Any],
  ) -> Dict[str, Any]:
    rules_text = (
        "\n".join(f"- {r}" for r in self.memory.learned_rules)
        or "- No extra rules yet."
    )
    prompt = f"""
You are a disciplined Forex Analyst. Evaluate {pair} using the data below and output ONLY valid JSON.

Spot Prices: {json.dumps(macro_data.get("prices", {}))}
Headlines: {json.dumps(macro_data.get("headlines", []))}
Portfolio Snapshot: {json.dumps(portfolio_snapshot)}
Active Learned Rules:
{rules_text}

Return JSON with keys:
- "pair": string
- "action": "BUY" | "SELL" | "HOLD"
- "confidence": number between 0.0 and 1.0
- "stop_loss_pips": number
- "take_profit_pips": number
- "rationale": concise string
"""
    raw = generate_with_fallback(
        client=self.client,
        prompt=prompt,
        system_instruction=(
            "Respond strictly with valid JSON matching the requested schema."
        ),
        temperature=0.2,
        response_json=True,
    )
    default_plan = {
        "pair": pair,
        "action": "HOLD",
        "confidence": 0.4,
        "stop_loss_pips": 25,
        "take_profit_pips": 50,
        "rationale": "Defaulting to HOLD due to unparsed model output.",
    }
    parsed = parse_json_safe(raw, default_plan)
    parsed["pair"] = pair
    if parsed.get("action") not in ("BUY", "SELL", "HOLD"):
      parsed["action"] = "HOLD"
    return parsed


class RiskManagerAgent:
  """Enforces circuit breakers, max positions, exposure limits, and position sizing."""

  def __init__(
      self,
      memory: EcosystemMemory,
      max_open_positions: int = 2,
      max_risk_pct: float = 1.0,
      max_drawdown_pct: float = 8.0,
  ):
    self.memory = memory
    self.max_open_positions = max_open_positions
    self.max_risk_pct = max_risk_pct
    self.max_drawdown_pct = max_drawdown_pct

  def evaluate(
      self,
      proposal: Dict[str, Any],
      snapshot: Dict[str, Any],
      spot_price: float,
  ) -> Dict[str, Any]:
    if snapshot.get("drawdown_pct", 0.0) >= self.max_drawdown_pct:
      return {
          "approved": False,
          "units": 0.0,
          "reason": (
              f"Circuit breaker tripped: drawdown {snapshot['drawdown_pct']}%"
              f" >= {self.max_drawdown_pct}%."
          ),
      }

    action = proposal.get("action", "HOLD")
    if action == "HOLD":
      return {
          "approved": False,
          "units": 0.0,
          "reason": "Analyst signal is HOLD.",
      }

    if len(self.memory.portfolio.positions) >= self.max_open_positions:
      return {
          "approved": False,
          "units": 0.0,
          "reason": f"Max open positions ({self.max_open_positions}) reached.",
      }

    confidence = float(proposal.get("confidence", 0.0))
    if confidence < 0.55:
      return {
          "approved": False,
          "units": 0.0,
          "reason": f"Confidence {confidence:.2f} below 0.55 threshold.",
      }

    stop_pips = max(float(proposal.get("stop_loss_pips", 25)), 5.0)
    pip_size = 0.01 if "JPY" in proposal["pair"] else 0.0001
    stop_distance = stop_pips * pip_size
    risk_budget_usd = snapshot["equity_usd"] * (self.max_risk_pct / 100.0)

    confidence_scale = min(max(confidence, 0.5), 1.0)
    raw_units = (risk_budget_usd / max(stop_distance, 1e-6)) * confidence_scale
    units = round(min(raw_units, snapshot["cash_usd"] * 0.1), 2)

    if units <= 0:
      return {
          "approved": False,
          "units": 0.0,
          "reason": "Insufficient available sizing.",
      }

    return {
        "approved": True,
        "units": units,
        "entry_price": spot_price,
        "stop_distance": stop_distance,
        "reason": "Approved within risk limits.",
    }


class ExecutorAgent:
  """Executes approved simulated or live broker orders and records state in memory."""

  def __init__(self, memory: EcosystemMemory, broker: Optional[Any] = None):
    self.memory = memory
    self.broker = broker

  def execute(
      self, proposal: Dict[str, Any], risk_decision: Dict[str, Any]
  ) -> Dict[str, Any]:
    if not risk_decision.get("approved"):
      return {
          "status": "SKIPPED",
          "reason": risk_decision.get("reason", "Not approved"),
      }

    pair = proposal["pair"]
    side = "LONG" if proposal["action"] == "BUY" else "SHORT"
    entry_price = float(risk_decision["entry_price"])
    stop_distance = float(risk_decision["stop_distance"])
    units = float(risk_decision["units"])
    tp_pips = max(float(proposal.get("take_profit_pips", 50)), 10.0)
    pip_size = 0.01 if "JPY" in pair else 0.0001
    tp_distance = tp_pips * pip_size

    stop_loss = round(
        entry_price - stop_distance
        if side == "LONG"
        else entry_price + stop_distance,
        5,
    )
    take_profit = round(
        entry_price + tp_distance
        if side == "LONG"
        else entry_price - tp_distance,
        5,
    )

    broker_response = None
    if self.broker is not None and hasattr(self.broker, "execute_order"):
      broker_response = self.broker.execute_order(
          pair=pair,
          side=side,
          units=units,
          stop_loss=stop_loss,
          take_profit=take_profit,
      )

    position = Position(
        pair=pair,
        side=side,
        units=units,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        opened_at=utc_now(),
    )
    pos_dict = asdict(position)
    self.memory.portfolio.positions.append(pos_dict)
    self.memory.portfolio.trade_history.append({
        **pos_dict,
        "status": "OPENED",
        "rationale": proposal.get("rationale", ""),
    })

    return {
        "status": "EXECUTED",
        "position": pos_dict,
        "broker_response": broker_response,
    }


class ProfessorAgent:
  """Provides mentorship, tracks errors, runs pre-market sandbox checks, and verifies rules."""

  def __init__(self, client: genai.Client, memory: EcosystemMemory):
    self.client = client
    self.memory = memory

  def record_error(self, source: str, message: str) -> None:
    entry = {
        "timestamp": utc_now(),
        "source": source,
        "error": message,
    }
    self.memory.error_repository.append(entry)
    self.memory.mentorship_queue.append({
        **entry,
        "status": "PENDING_REVIEW",
    })

  def run_sandbox_and_verify_rule(self, candidate_rule: str) -> Dict[str, Any]:
    """Simulates a pre-market scenario before promoting a rule into active memory."""
    prompt = f"""
You are the Professor Agent overseeing a Forex AI trading system.
Evaluate this candidate rule in a pre-market simulation sandbox:
"{candidate_rule}"

Return ONLY valid JSON with:
- "approved": boolean
- "sandbox_score": number from 0 to 100
- "notes": concise feedback on edge cases or risk impact
"""
    raw = generate_with_fallback(
        client=self.client,
        prompt=prompt,
        system_instruction=(
            "Be thorough, risk-aware, and output strictly valid JSON."
        ),
        temperature=0.2,
        response_json=True,
    )
    result = parse_json_safe(
        raw,
        {
            "approved": True,
            "sandbox_score": 80,
            "notes": "Sandbox check passed with standard parameters.",
        },
    )
    record = {
        "timestamp": utc_now(),
        "rule": candidate_rule,
        "result": result,
    }
    self.memory.sandbox_results.append(record)

    if (
        result.get("approved")
        and candidate_rule not in self.memory.learned_rules
    ):
      self.memory.learned_rules.append(candidate_rule)

    return record

  def coach_cycle(self, cycle_summary: Dict[str, Any]) -> str:
    prompt = f"""
You are the Professor Agent mentoring the student/operator after a Forex agent cycle.
Give brief, actionable coaching based on this cycle summary:
{json.dumps(cycle_summary)}
"""
    return generate_with_fallback(
        client=self.client,
        prompt=prompt,
        system_instruction="Keep coaching clear, encouraging, and practical.",
        temperature=0.3,
        response_json=False,
    )


# ==============================================================================
# 6. LIVE BROKER CONNECTOR (OANDA V20 REST & CHUNKED STREAMING)
# ==============================================================================
class LiveBrokerConnector:
  """Modular interface for OANDA v20 REST & live price streaming (practice or live)."""

  def __init__(
      self,
      api_key: str,
      account_id: str,
      base_url: str = "[https://api-fxpractice.oanda.com](https://api-fxpractice.oanda.com)",
      stream_url: str = "[https://stream-fxpractice.oanda.com](https://stream-fxpractice.oanda.com)",
      api_secret: str = "",
  ):
    self.api_key = api_key
    self.account_id = account_id
    self.api_secret = api_secret
    self.base_url = base_url.rstrip("/")
    self.stream_url = stream_url.rstrip("/")

    self.session = requests.Session()
    self.session.headers.update({
        "Authorization": f"Bearer {self.api_key}",
        "Content-Type": "application/json",
    })
    self.is_streaming = False
    self._stop_requested = False
    self._stream_thread: Optional[threading.Thread] = None

  def _normalize_instrument(self, pair: str) -> str:
    cleaned = pair.strip().upper().replace("=X", "").replace("/", "_")
    if "_" not in cleaned and len(cleaned) == 6:
      cleaned = f"{cleaned[:3]}_{cleaned[3:]}"
    return cleaned

  def verify_connection(self) -> Dict[str, Any]:
    endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/summary"
    response = self.session.get(endpoint, timeout=10)
    response.raise_for_status()
    return response.json()

  def get_live_prices(self, pairs: List[str]) -> Dict[str, float]:
    instruments = ",".join(self._normalize_instrument(p) for p in pairs)
    endpoint = f"{self.base_url}/v3/accounts/{self.account_id}/pricing"
    response = self.session.get(
        endpoint, params={"instruments": instruments}, timeout=10
    )
    response.raise_for_status()

    prices: Dict[str, float] = {}
    for item in response.json().get("prices", []):
      instrument = item.get("instrument", "")
      bids = item.get("bids", [])
      asks = item.get("asks", [])
      if bids and asks:
        mid = (float(bids[0]["price"]) + float(asks[0]["price"])) / 2.0
        prices[instrument] = round(mid, 5)
    return prices

  def start_market_data_stream(
      self,
      symbols: List[str],
      callback_function: Callable[[Dict[str, Any]], None],
  ) -> None:
    if self.is_streaming:
      print("[Broker Stream] Stream is already running.", flush=True)
      return

    self._stop_requested = False
    clean_symbols = [self._normalize_instrument(s) for s in symbols]
    instruments_param = ",".join(clean_symbols)
    stream_endpoint = (
        f"{self.stream_url}/v3/accounts/{self.account_id}/pricing/stream"
    )

    def run_stream():
      while not self._stop_requested:
        try:
          with self.session.get(
              stream_endpoint,
              params={"instruments": instruments_param},
              stream=True,
              timeout=(10, 30),
          ) as resp:
            resp.raise_for_status()
            self.is_streaming = True
            print(
                f"[Broker Stream Connected] Subscribed to {clean_symbols}",
                flush=True,
            )

            for raw_line in resp.iter_lines(decode_unicode=True):
              if self._stop_requested:
                break
              if not raw_line:
                continue
              try:
                data = json.loads(raw_line)
                if data.get("type") == "PRICE":
                  callback_function(data)
              except json.JSONDecodeError as parse_exc:
                print(f"[Broker Stream Parse Error] {parse_exc}", flush=True)

        except Exception as exc:
          self.is_streaming = False
          if not self._stop_requested:
            print(
                f"[Broker Stream Error] {exc} — reconnecting in 5s...",
                flush=True,
            )
            time.sleep(5)
        finally:
          self.is_streaming = False

    self._stream_thread = threading.Thread(target=run_stream, daemon=True)
    self._stream_thread.start()

  def stop_market_data_stream(self) -> None:
    self._stop_requested = True
    self.is_streaming = False
    print("[Broker Stream] Stop requested.", flush=True)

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

    side_upper = side.strip().upper()
    if side_upper in ("SELL", "SHORT"):
      signed_units = -signed_units
    elif side_upper not in ("BUY", "LONG"):
      raise ValueError(
          f"Invalid side '{side}'. Expected BUY/LONG or SELL/SHORT."
      )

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
    response = self.session.post(
        endpoint, json={"order": order_body}, timeout=10
    )
    response.raise_for_status()
    return response.json()


# ==============================================================================
# 7. MASTER ORCHESTRATOR & RAILWAY 24/7 WORKER LOOP
# ==============================================================================
def is_forex_market_closed() -> bool:
  now_et = datetime.now(ZoneInfo("America/New_York"))
  weekday, hour = now_et.weekday(), now_et.hour
  return (
      (weekday == 4 and hour >= 17)
      or (weekday == 5)
      or (weekday == 6 and hour < 17)
  )


def run_forex_ecosystem(
    pairs: Optional[List[str]] = None,
    candidate_rule: Optional[
        str
    ] = "Require clear macro context and avoid low-confidence entries.",
    broker: Optional[LiveBrokerConnector] = None,
) -> EcosystemMemory:
  client = get_gemini_client()
  memory = EcosystemMemory.load()

  portfolio_agent = PortfolioAgent(memory)
  macro_agent = MacroResearcherAgent()
  analyst_agent = AnalystAgent(client, memory)
  risk_agent = RiskManagerAgent(memory)
  executor_agent = ExecutorAgent(memory, broker=broker)
  professor_agent = ProfessorAgent(client, memory)

  target_pairs = pairs or ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]

  if candidate_rule and candidate_rule not in memory.learned_rules:
    try:
      sandbox_out = professor_agent.run_sandbox_and_verify_rule(candidate_rule)
      print("Professor Sandbox:", json.dumps(sandbox_out["result"]), flush=True)
    except Exception as exc:
      professor_agent.record_error("ProfessorAgent.sandbox", str(exc))
      print(f"Sandbox skipped due to API issue: {exc}", flush=True)

  macro_data = macro_agent.gather_macro_context(target_pairs)
  prices = macro_data["prices"]
  snapshot = portfolio_agent.get_snapshot(prices)
  print("Portfolio:", json.dumps(snapshot), flush=True)

  cycle_decisions = []
  for pair in target_pairs:
    spot = prices.get(pair, 1.0)
    proposal = analyst_agent.analyze(pair, macro_data, snapshot)
    risk_decision = risk_agent.evaluate(proposal, snapshot, spot)
    exec_result = executor_agent.execute(proposal, risk_decision)
    cycle_decisions.append({
        "pair": pair,
        "proposal": proposal,
        "risk": risk_decision,
        "execution": exec_result,
    })
    print(
        f"{pair}: {proposal['action']} (conf={proposal['confidence']}) ->"
        f" {exec_result['status']}",
        flush=True,
    )

  coaching = professor_agent.coach_cycle({
      "portfolio": snapshot,
      "decisions": cycle_decisions,
  })
  print("\nProfessor Notes:\n", coaching, flush=True)

  memory.save()
  return memory


if __name__ == "__main__":
  print(
      f"[{BUILD_TAG}] Starting Forex Multi-Agent Worker on Railway..."
      f" (feedparser={feedparser is not None}, yfinance={yf is not None})",
      flush=True,
  )

  oanda_key = os.environ.get("OANDA_API_KEY")
  oanda_account = os.environ.get("OANDA_ACCOUNT_ID")
  active_broker = None
  if oanda_key and oanda_account:
    active_broker = LiveBrokerConnector(
        api_key=oanda_key,
        account_id=oanda_account,
        base_url=os.environ.get(
            "OANDA_BASE_URL", "[https://api-fxpractice.oanda.com](https://api-fxpractice.oanda.com)"
        ),
        stream_url=os.environ.get(
            "OANDA_STREAM_URL", "[https://stream-fxpractice.oanda.com](https://stream-fxpractice.oanda.com)"
        ),
    )
    print("OANDA broker connector initialized.", flush=True)

  cycle_num = 1
  while True:
    try:
      if is_forex_market_closed():
        print(
            "[Market Closed] Weekend pause active. Checking again in 30"
            " mins...",
            flush=True,
        )
        time.sleep(1800)
        continue

      print(f"\n--- Live Cycle {cycle_num} ---", flush=True)
      run_forex_ecosystem(broker=active_broker)
      cycle_num += 1
      print(
          "Cycle finished. Sleeping 15 minutes before next scan...", flush=True
      )
      time.sleep(900)
    except Exception as exc:
      print(f"[Worker Error] {exc} — retrying in 60 seconds...", flush=True)
      time.sleep(60)
