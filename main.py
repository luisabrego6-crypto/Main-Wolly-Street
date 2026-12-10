from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import html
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
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

try:
  import redis
except Exception:
  redis = None

from google import genai
from google.genai import types
import pandas as pd
import requests

BUILD_TAG: Final[str] = "MAIN-WOLLY-STREET-V16-SURPRISE-RISK-ESCALATION"
FAST_MONITOR_INTERVAL_SEC: Final[int] = 60
FULL_DEBATE_INTERVAL_SEC: Final[int] = 900
PROFESSOR_LIBRARY_INTERVAL_SEC: Final[int] = 300
SHUTDOWN_EVENT = threading.Event()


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

  _DISCOVERED_MODELS = (
      [m for m in MODEL_CANDIDATES if m in available_on_api]
      if available_on_api
      else list(MODEL_CANDIDATES)
  )
  return _DISCOVERED_MODELS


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
    enable_google_search: bool = False,
) -> str:
  tools_list = (
      [types.Tool(google_search=types.GoogleSearch())]
      if enable_google_search
      else None
  )
  config = types.GenerateContentConfig(
      system_instruction=system_instruction,
      temperature=temperature,
      response_mime_type=(
          "application/json"
          if (response_json and not enable_google_search)
          else "text/plain"
      ),
      tools=tools_list,
  )
  models = _get_active_model_list(rotator)
  last_error: Optional[Exception] = None

  for model_name in models:
    if SHUTDOWN_EVENT.is_set():
      raise RuntimeError("Shutdown requested during model generation.")
    for key_label, client in rotator.iter_clients_round_robin():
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
              f"[Key Rotate] {key_label} hit 429/503 on {model_name}",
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
          break
        print(f"[Fallback warning] {key_label} / {model_name}: {exc}", flush=True)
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
  start_idx = cleaned.find("{")
  end_idx = cleaned.rfind("}")
  if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
    cleaned = cleaned[start_idx : end_idx + 1]
  try:
    data = json.loads(cleaned)
    return data if isinstance(data, dict) else fallback
  except Exception:
    return fallback


# ==============================================================================
# 2. CLEAN 40-SOURCE INSTITUTIONAL WATCHLIST & LIVE WEB RESEARCH ENGINE
# ==============================================================================
_MD_LINK_RE = re.compile(r"^\[([^\]]+)\]\(([^)]+)\)$")
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def clean_source_url(raw_url: str) -> str:
  text = (raw_url or "").strip()
  match = _MD_LINK_RE.match(text)
  if match:
    return (match.group(2) or match.group(1)).strip()
  return text.strip("<>").strip()


def _clean_html_text(raw_text: str) -> str:
  no_tags = _TAG_STRIP_RE.sub(" ", raw_text or "")
  return " ".join(html.unescape(no_tags).split()).strip()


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


class LiveWebResearcher:
  """Real-time internet search, RSS watchlist reader, and webpage text lookup."""

  HEADERS: Final[Dict[str, str]] = {
      "User-Agent": (
          "Mozilla/5.0 (compatible; WollyStreetAgents/1.0; +[https://example.local](https://example.local))"
      )
  }

  @classmethod
  def search_web(
      cls,
      query: str,
      max_results: int = 8,
      timeout_sec: float = 5.0,
  ) -> List[Dict[str, str]]:
    q = (query or "").strip()
    if not q:
      return []
    results: List[Dict[str, str]] = []
    seen_titles: Set[str] = set()

    gn_url = (
        f"[https://news.google.com/rss/search?q=](https://news.google.com/rss/search?q=){quote_plus(q)}+when:3d"
        "&hl=en-US&gl=US&ceid=US:en"
    )
    try:
      resp = requests.get(gn_url, headers=cls.HEADERS, timeout=timeout_sec)
      if resp.status_code == 200 and resp.text:
        root = ET.fromstring(resp.text)
        for item in root.findall(".//item")[:max_results]:
          title = _clean_html_text(item.findtext("title") or "")
          link = (item.findtext("link") or "").strip()
          pub_date = (item.findtext("pubDate") or "").strip()
          desc = _clean_html_text(item.findtext("description") or "")[:240]
          if title and title not in seen_titles:
            seen_titles.add(title)
            results.append({
                "source": "WebSearch:GoogleNews",
                "title": title,
                "snippet": desc,
                "url": link,
                "published": pub_date,
            })
    except Exception:
      pass

    if len(results) < max_results:
      ddg_url = (
          f"[https://api.duckduckgo.com/?q=](https://api.duckduckgo.com/?q=){quote_plus(q)}"
          "&format=json&no_html=1&skip_disambig=1"
      )
      try:
        resp = requests.get(ddg_url, headers=cls.HEADERS, timeout=timeout_sec)
        if resp.status_code == 200 and resp.text:
          data = resp.json()
          abstract = _clean_html_text(data.get("AbstractText") or "")
          abstract_url = str(data.get("AbstractURL") or "")
          heading = _clean_html_text(data.get("Heading") or q)
          if abstract and heading not in seen_titles:
            seen_titles.add(heading)
            results.append({
                "source": f"WebReference:{data.get('AbstractSource') or 'DDG'}",
                "title": heading,
                "snippet": abstract[:300],
                "url": abstract_url,
                "published": utc_now(),
            })
          for topic in (data.get("RelatedTopics") or [])[:4]:
            if isinstance(topic, dict) and topic.get("Text"):
              t_text = _clean_html_text(str(topic.get("Text")))
              t_url = str(topic.get("FirstURL") or "")
              if t_text and t_text[:80] not in seen_titles:
                seen_titles.add(t_text[:80])
                results.append({
                    "source": "WebReference:DDG",
                    "title": t_text[:120],
                    "snippet": t_text[:280],
                    "url": t_url,
                    "published": utc_now(),
                })
      except Exception:
        pass

    return results[:max_results]

  @classmethod
  def fetch_webpage_summary(
      cls, url: str, max_chars: int = 1200, timeout_sec: float = 5.0
  ) -> str:
    clean_url = clean_source_url(url)
    if not clean_url.startswith(("http://", "https://")):
      return ""
    try:
      resp = requests.get(clean_url, headers=cls.HEADERS, timeout=timeout_sec)
      if resp.status_code != 200 or not resp.text:
        return ""
      body = re.sub(
          r"<(script|style)[^>]*>.*?</\1>",
          " ",
          resp.text,
          flags=re.IGNORECASE | re.DOTALL,
      )
      return _clean_html_text(body)[:max_chars]
    except Exception:
      return ""

  @classmethod
  def fetch_watchlist_headlines(
      cls,
      dynamic_sources: Optional[Dict[str, str]] = None,
      max_feeds: int = 12,
      items_per_feed: int = 2,
      timeout_sec: float = 4.0,
  ) -> List[str]:
    all_sources: Dict[str, str] = dict(SOURCES_40)
    for name, raw_val in (dynamic_sources or {}).items():
      url = raw_val.split("] ", 1)[-1] if "] " in raw_val else raw_val
      all_sources[name] = clean_source_url(url)

    selected = random.sample(
        list(all_sources.items()), k=min(max_feeds, len(all_sources))
    )

    def _pull_one(item: Tuple[str, str]) -> List[str]:
      source_name, url = item
      out: List[str] = []
      try:
        resp = requests.get(url, headers=cls.HEADERS, timeout=timeout_sec)
        if resp.status_code != 200 or not resp.text:
          return out
        root = ET.fromstring(resp.text)
        titles = root.findall(".//item/title") or root.findall(
            ".//{[http://www.w3.org/2005/Atom](http://www.w3.org/2005/Atom)}entry/{[http://www.w3.org/2005/Atom](http://www.w3.org/2005/Atom)}title"
        )
        for t in titles[:items_per_feed]:
          txt = _clean_html_text(t.text or "")
          if txt:
            out.append(f"[{source_name}] {txt}")
      except Exception:
        pass
      return out

    collected: List[str] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
      for batch in pool.map(_pull_one, selected):
        collected.extend(batch)
    return collected


# ==============================================================================
# 3. ATOMIC STATE STORE, PORTFOLIO & ECOSYSTEM MEMORY
# ==============================================================================
DATA_DIR = "/app/data" if os.path.isdir("/app/data") else "."
MEMORY_FILE = os.path.join(DATA_DIR, "forex_ecosystem_memory.json")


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
      except Exception:
        pass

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
    checkpoint = {"saved_at": utc_now(), "stage": stage, "state": state_dict}
    if self.client is not None:
      try:
        self.client.set(self._key("checkpoint"), json.dumps(checkpoint))
        self.redis_connected = True
      except Exception:
        self.redis_connected = False
    try:
      self._atomic_write_json(self.fallback_file, state_dict)
    except Exception:
      pass
    self.last_save_latency_ms = round((time.time() - t0) * 1000, 1)

  def load_state(self) -> Dict[str, Any]:
    if self.client is not None:
      try:
        raw = self.client.get(self._key("checkpoint"))
        if raw:
          parsed = json.loads(raw)
          if isinstance(parsed, dict) and isinstance(parsed.get("state"), dict):
            return parsed["state"]
      except Exception:
        pass
    if os.path.exists(self.fallback_file):
      try:
        with open(self.fallback_file, "r", encoding="utf-8") as f:
          loaded = json.load(f)
          if isinstance(loaded, dict):
            return loaded
      except Exception:
        pass
    return {}

  def close_connections(self) -> None:
    if self.client is not None:
      try:
        self.client.close()
      except Exception:
        pass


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


# ==============================================================================
# 4. SESSION GUARD, REGIME CLASSIFIER & RANGE/ANALOGUE CONTEXT
# ==============================================================================
def compute_usd_per_price_unit(pair: str, spot_price: float) -> float:
  clean = pair.upper().replace("=X", "").replace("/", "_")
  if clean.endswith("USD") or clean.endswith("_USD"):
    return 1.0
  if clean.startswith("USD") and spot_price > 0:
    return 1.0 / spot_price
  return 1.0


class SessionAndBlackoutGuard:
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
    hour_et = now_et.hour
    if 8 <= hour_et < 12:
      return True, "LONDON_NY_OVERLAP_PEAK"
    if 3 <= hour_et < 8:
      return True, "LONDON_SESSION"
    if 12 <= hour_et < 17:
      return True, "NEW_YORK_AFTERNOON"
    return True, "ASIAN_OFF_PEAK"


class RegimeClassificationModule:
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
          "allow_pullback_entry": True,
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

    if bias_4h == "BULLISH" and bias_1h in ("BULLISH", "NEUTRAL"):
      regime = "TRENDING_BULL"
    elif bias_4h == "BEARISH" and bias_1h in ("BEARISH", "NEUTRAL"):
      regime = "TRENDING_BEAR"
    elif atr_pips_1h >= 45.0:
      regime = "HIGH_VOL"
    else:
      regime = "RANGING"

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
        "allow_pullback_entry": True,
    }


def find_historical_regime_analogues(
    memory: EcosystemMemory,
    pair: str,
    regime: str,
    limit: int = 5,
) -> Dict[str, Any]:
  matching_trades = [
      t
      for t in memory.portfolio.trade_history
      if t.get("status") == "CLOSED"
      and (t.get("pair") == pair or t.get("regime_at_entry") == regime)
  ][-limit:]
  pnls = [float(t.get("realized_pnl", 0.0)) for t in matching_trades]
  wins = sum(1 for p in pnls if p > 0)
  avg_pnl = round(sum(pnls) / len(pnls), 2) if pnls else 0.0
  return {
      "pair": pair,
      "regime": regime,
      "sample_trades": len(matching_trades),
      "wins": wins,
      "avg_pnl_usd": avg_pnl,
      "regime_stats": memory.regime_stats.get(regime, {}),
      "recent_analogues": matching_trades,
  }


def build_range_and_rsi_context(
    pair: str,
    df_1h: Optional[pd.DataFrame],
    regime_info: Dict[str, Any],
) -> Dict[str, Any]:
  spot = float(regime_info.get("spot_price", 0.0))
  pip_size = float(regime_info.get("pip_size", 0.0001))
  rsi_1h = float(regime_info.get("rsi_1h", 50.0))

  if df_1h is None or df_1h.empty or len(df_1h) < 12 or spot <= 0:
    return {
        "pair": pair,
        "range_high": spot,
        "range_low": spot,
        "range_pos_pct": 50.0,
        "rsi_1h": rsi_1h,
        "suggested_edge_bias": "HOLD",
    }

  window = df_1h.tail(24)
  range_high = float(window["High"].astype(float).max())
  range_low = float(window["Low"].astype(float).min())
  span = max(range_high - range_low, pip_size)
  range_pos_pct = round(((spot - range_low) / span) * 100.0, 1)

  if range_pos_pct <= 25.0 or rsi_1h <= 35.0:
    edge_bias = "BUY"
  elif range_pos_pct >= 75.0 or rsi_1h >= 65.0:
    edge_bias = "SELL"
  else:
    edge_bias = "HOLD"

  return {
      "pair": pair,
      "range_high": round(range_high, 6),
      "range_low": round(range_low, 6),
      "range_pos_pct": range_pos_pct,
      "rsi_1h": rsi_1h,
      "suggested_edge_bias": edge_bias,
  }


# ==============================================================================
# 5. RESEARCHER SURPRISE DETECTOR, RISK ESCALATION & ANALYST/INVESTIGATOR
# ==============================================================================
SURPRISE_SHOCK_KEYWORDS: Final[Tuple[str, ...]] = (
    "emergency",
    "unscheduled",
    "surprise",
    "shock",
    "intervention",
    "pivot",
    "sanction",
    "tariff",
    "escalation",
    "ceasefire",
    "outage",
    "shortage",
    "hawkish",
    "dovish",
    "flash",
    "breakout",
    "selloff",
    "surge",
    "plunge",
)


@dataclass
class ResearcherSurpriseTracker:
  known_sources: Set[str] = field(default_factory=set)
  previous_titles: Set[str] = field(default_factory=set)
  recent_reports: List[Dict[str, Any]] = field(default_factory=list)


def detect_hidden_changes_and_surprises(
    pair: str,
    regime_info: Dict[str, Any],
    web_findings: List[Dict[str, str]],
    headlines: List[str],
    tracker: Optional[ResearcherSurpriseTracker] = None,
) -> Dict[str, Any]:
  """Identifies new outlets, unseeded/niche sources, and sudden shock/shift signals."""
  active_tracker = tracker or ResearcherSurpriseTracker()
  current_sources: Set[str] = set()
  current_titles: Set[str] = set()
  surprise_items: List[Dict[str, Any]] = []
  new_outlets: List[str] = []

  for item in web_findings:
    src = str(item.get("source") or "WebUnknown").strip()
    title = str(item.get("title") or "").strip()
    snippet = str(item.get("snippet") or "").strip()
    url = str(item.get("url") or "").strip()
    if not title:
      continue

    current_sources.add(src)
    current_titles.add(title)

    is_new_source = src not in active_tracker.known_sources
    is_new_title = title not in active_tracker.previous_titles
    combined_lower = f"{title} {snippet}".lower()
    matched_terms = [
        kw for kw in SURPRISE_SHOCK_KEYWORDS if kw in combined_lower
    ]

    if is_new_source and src not in new_outlets:
      new_outlets.append(src)

    if matched_terms or (is_new_source and is_new_title):
      surprise_items.append({
          "source": src,
          "title": title,
          "is_new_outlet": is_new_source,
          "is_new_story": is_new_title,
          "shock_keywords": matched_terms,
          "url": url,
      })

  for hl in headlines:
    text = str(hl or "").strip()
    if not text:
      continue
    src_name = "Watchlist"
    title_part = text
    if text.startswith("[") and "] " in text:
      raw_src, rest = text[1:].split("] ", 1)
      src_name = raw_src.strip()
      title_part = rest.strip()

    current_sources.add(src_name)
    current_titles.add(title_part)

    is_new_source = src_name not in active_tracker.known_sources
    is_new_title = title_part not in active_tracker.previous_titles
    lower_hl = title_part.lower()
    matched_terms = [kw for kw in SURPRISE_SHOCK_KEYWORDS if kw in lower_hl]

    if is_new_source and src_name not in new_outlets:
      new_outlets.append(src_name)

    if matched_terms or is_new_source:
      surprise_items.append({
          "source": src_name,
          "title": title_part,
          "is_new_outlet": is_new_source,
          "is_new_story": is_new_title,
          "shock_keywords": matched_terms,
          "url": "",
      })

  active_tracker.known_sources.update(current_sources)
  active_tracker.previous_titles = current_titles

  shock_level = (
      "ELEVATED"
      if len(surprise_items) >= 2
      else ("WATCH" if surprise_items else "NORMAL")
  )

  report: Dict[str, Any] = {
      "timestamp_utc": utc_now(),
      "pair": pair,
      "regime": regime_info.get("regime", "RANGING"),
      "shock_level": shock_level,
      "new_outlets": new_outlets[:10],
      "surprise_alerts": surprise_items[:8],
      "summary": (
          f"[{shock_level}] {len(surprise_items)} surprise/shift item(s), "
          f"{len(new_outlets)} new outlet(s) on {pair.replace('=X', '')}"
      ),
  }
  active_tracker.recent_reports.append(report)
  active_tracker.recent_reports = active_tracker.recent_reports[-30:]
  return report


def escalate_surprise_to_risk_and_portfolio(
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    surprise_report: Dict[str, Any],
    library: Optional["ProfessorLibraryState"] = None,
) -> Dict[str, Any]:
  """Routes urgent researcher surprise alerts straight to RiskManagerAgent & PortfolioManagerAgent."""
  shock_level = str(surprise_report.get("shock_level", "NORMAL")).upper()
  pair = str(surprise_report.get("pair", ""))
  summary = str(surprise_report.get("summary", ""))

  if shock_level != "ELEVATED":
    return {"escalated": False, "shock_level": shock_level, "pair": pair}

  urgent_directive = {
      "timestamp_utc": utc_now(),
      "pair": pair,
      "source_agent": "ResearcherAgent",
      "recipients": ["RiskManagerAgent", "PortfolioManagerAgent"],
      "action_required": "TIGHTEN_STOPS_AND_PROTECT_CAPITAL",
      "tighten_stops": True,
      "pause_new_entries": True,
      "summary": summary,
      "alerts": surprise_report.get("surprise_alerts", []),
  }

  escalations = list(memory.module_telemetry.get("urgent_risk_escalations", []))
  escalations.append(urgent_directive)
  memory.module_telemetry["urgent_risk_escalations"] = escalations[-20:]

  protective_proposals = [
      {
          "agent": "RiskManagerAgent",
          "action": "HOLD",
          "confidence": 0.80,
          "rationale": (
              f"Urgent surprise escalation on {pair}: protect capital"
              f" ({summary})"
          ),
          "rule_ids": ["R_URGENT_SURPRISE_RISK"],
      },
      {
          "agent": "PortfolioManagerAgent",
          "action": "HOLD",
          "confidence": 0.78,
          "rationale": (
              f"Urgent surprise escalation on {pair}: hold new exposure"
              f" ({summary})"
          ),
          "rule_ids": ["R_URGENT_SURPRISE_PORTFOLIO"],
      },
  ]
  memory.agent_proposals.extend(protective_proposals)
  memory.agent_proposals = memory.agent_proposals[-25:]

  if library is not None:
    ask_professor_question(
        library=library,
        requester="RiskManagerAgent",
        question=(
            f"Urgent surprise report on {pair}: verify shock impact and capital"
            f" protection. {summary}"
        ),
        pair=pair.replace("=X", ""),
        regime=str(surprise_report.get("regime", "HIGH_VOL")),
        context={"urgent_directive": urgent_directive},
    )

  memory.save(store, stage="SURPRISE_ESCALATED_TO_RISK")
  return {
      "escalated": True,
      "recipients": ["RiskManagerAgent", "PortfolioManagerAgent"],
      "directive": urgent_directive,
  }


def run_researcher_agent(
    pair: str,
    regime_info: Dict[str, Any],
    memory: Optional[EcosystemMemory] = None,
    store: Optional[DecentralizedStateStore] = None,
    library: Optional["ProfessorLibraryState"] = None,
    tracker: Optional[ResearcherSurpriseTracker] = None,
    base_headlines: Optional[List[str]] = None,
    max_web_hits: int = 6,
) -> Dict[str, Any]:
  """Gathers live web news, checks for new outlets/surprises, and escalates shocks to Risk/Portfolio."""
  clean_pair = pair.replace("=X", "")
  queries = [
      f"{clean_pair} forex interest rates central bank",
      f"{clean_pair} market news geopolitics economy",
      f"{clean_pair} surprise move breakout intervention risk",
      "semiconductor tech supply chain geopolitics dollar",
  ]

  web_findings: List[Dict[str, str]] = []
  seen_titles: Set[str] = set()
  for q in queries:
    if SHUTDOWN_EVENT.is_set():
      break
    for hit in LiveWebResearcher.search_web(q, max_results=max_web_hits):
      title = hit.get("title", "")
      if title and title not in seen_titles:
        seen_titles.add(title)
        web_findings.append(hit)

  top_url = next((h.get("url", "") for h in web_findings if h.get("url")), "")
  article_excerpt = (
      LiveWebResearcher.fetch_webpage_summary(top_url, max_chars=900)
      if top_url
      else ""
  )

  merged_headlines = list(
      dict.fromkeys(
          (base_headlines or [])
          + [f"[{h['source']}] {h['title']}" for h in web_findings[:10]]
      )
  )[:14]

  surprise_report = detect_hidden_changes_and_surprises(
      pair=pair,
      regime_info=regime_info,
      web_findings=web_findings,
      headlines=merged_headlines,
      tracker=tracker,
  )

  escalation: Dict[str, Any] = {"escalated": False}
  if memory is not None and store is not None:
    memory.module_telemetry["researcher_surprise_report"] = surprise_report
    escalation = escalate_surprise_to_risk_and_portfolio(
        memory=memory,
        store=store,
        surprise_report=surprise_report,
        library=library,
    )

  return {
      "agent": "ResearcherAgent",
      "pair": pair,
      "regime": regime_info.get("regime", "RANGING"),
      "headlines": merged_headlines,
      "web_findings": web_findings[:8],
      "article_excerpt": article_excerpt,
      "surprise_report": surprise_report,
      "escalation": escalation,
  }


def run_analyst_agent(
    rotator: Optional[GeminiKeyRotator],
    memory: EcosystemMemory,
    pair: str,
    regime_info: Dict[str, Any],
    research_pack: Dict[str, Any],
    range_ctx: Optional[Dict[str, Any]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
  """Combines live web research, surprise alerts, technicals, and rules into a proposal."""
  bias_4h = str(regime_info.get("bias_4h", "NEUTRAL")).upper()
  bias_1h = str(regime_info.get("bias_1h", "NEUTRAL")).upper()
  edge_bias = str((range_ctx or {}).get("suggested_edge_bias", "HOLD")).upper()
  surprise = research_pack.get("surprise_report") or {}

  fallback_action = "HOLD"
  if str(surprise.get("shock_level", "")).upper() == "ELEVATED":
    fallback_action = "HOLD"
  elif "BULL" in bias_4h or "BULL" in bias_1h:
    fallback_action = "BUY"
  elif "BEAR" in bias_4h or "BEAR" in bias_1h:
    fallback_action = "SELL"
  elif edge_bias in ("BUY", "SELL"):
    fallback_action = edge_bias

  fallback_conf = 0.45 if fallback_action != "HOLD" else 0.25
  proposal: Dict[str, Any] = {
      "agent": "AnalystAgent",
      "action": fallback_action,
      "confidence": fallback_conf,
      "rationale": (
          f"Bias 4H={bias_4h}/1H={bias_1h}, edge={edge_bias}, "
          f"surprise={surprise.get('shock_level', 'NORMAL')}"
      ),
      "rule_ids": ["R_RESEARCH_ANALYST_WEB"],
  }

  if use_llm and rotator is not None and not SHUTDOWN_EVENT.is_set():
    prompt = (
        "You are AnalystAgent in a multi-agent FX system.\n"
        "Combine multi-timeframe technicals, range/RSI context, learned rules, "
        "surprise/new-outlet report, and live web research to recommend BUY, SELL, or HOLD.\n"
        f"Pair: {pair}\n"
        f"Regime info: {json.dumps(regime_info)}\n"
        f"Range context: {json.dumps(range_ctx or {})}\n"
        f"Surprise report: {json.dumps(surprise)}\n"
        f"Researcher web findings: {json.dumps(research_pack.get('web_findings', [])[:6])}\n"
        f"Article excerpt: {json.dumps(research_pack.get('article_excerpt', '')[:600])}\n"
        f"Learned rules: {json.dumps(memory.learned_rules[-6:])}\n"
        "Return ONLY valid JSON:\n"
        '{"action":"BUY|SELL|HOLD","confidence":0.55,"rationale":"concise reason","rule_ids":["R_RESEARCH_ANALYST_WEB"]}'
    )
    try:
      raw = generate_with_fallback(
          rotator,
          prompt=prompt,
          system_instruction=(
              "Evaluate live web news, surprises, geopolitics, tech/macro "
              "drivers, and technical structure. Output calibrated BUY/SELL/HOLD JSON."
          ),
          temperature=0.2,
          response_json=True,
      )
      parsed = parse_json_safe(raw, {})
      act = str(parsed.get("action", fallback_action)).upper()
      act = (
          "BUY"
          if act in ("BUY", "LONG")
          else ("SELL" if act in ("SELL", "SHORT") else "HOLD")
      )
      conf = max(
          0.0,
          min(0.90, round(float(parsed.get("confidence", fallback_conf)), 3)),
      )
      rat = str(parsed.get("rationale", proposal["rationale"])).strip()
      rids = [
          str(r)
          for r in (parsed.get("rule_ids") or ["R_RESEARCH_ANALYST_WEB"])
          if r
      ]
      proposal = {
          "agent": "AnalystAgent",
          "action": act,
          "confidence": conf,
          "rationale": rat or proposal["rationale"],
          "rule_ids": rids or ["R_RESEARCH_ANALYST_WEB"],
      }
    except Exception as exc:
      print(f"[AnalystAgent Fallback] {pair}: {exc}", flush=True)

  return proposal


def investigate_uncertain_market(
    rotator: Optional[GeminiKeyRotator],
    memory: EcosystemMemory,
    pair: str,
    regime_info: Dict[str, Any],
    df_1h: Optional[pd.DataFrame] = None,
    headlines: Optional[List[str]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
  """Investigates RANGING, HIGH_VOL, or mixed setups using analogues, range/RSI, and live web search."""
  regime = str(regime_info.get("regime", "RANGING"))
  analogues = find_historical_regime_analogues(memory, pair, regime)
  range_ctx = build_range_and_rsi_context(pair, df_1h, regime_info)

  clean_pair = pair.replace("=X", "")
  live_web_hits = LiveWebResearcher.search_web(
      f"{clean_pair} forex central bank outlook", max_results=5
  )
  web_headlines = [f"[{h['source']}] {h['title']}" for h in live_web_hits]
  combined_headlines = list(dict.fromkeys((headlines or []) + web_headlines))[:14]

  fallback_action = range_ctx.get("suggested_edge_bias", "HOLD")
  fallback_conf = 0.42 if fallback_action in ("BUY", "SELL") else 0.25
  thesis: Dict[str, Any] = {
      "probable_bias": fallback_action,
      "setup_type": "MEAN_REVERSION" if fallback_action != "HOLD" else "RANGE_WAIT",
      "confidence": fallback_conf,
      "key_drivers": [
          f"regime={regime}",
          f"range_pos={range_ctx.get('range_pos_pct')}%",
          f"rsi_1h={range_ctx.get('rsi_1h')}",
      ],
      "analogues_summary": (
          f"n={analogues['sample_trades']}, avg_pnl=${analogues['avg_pnl_usd']}"
      ),
  }

  if use_llm and rotator is not None and not SHUTDOWN_EVENT.is_set():
    prompt = (
        "Investigate an uncertain or ranging FX setup and estimate probable direction.\n"
        f"Pair: {pair}\n"
        f"Regime info: {json.dumps(regime_info)}\n"
        f"Range & RSI context: {json.dumps(range_ctx)}\n"
        f"Historical regime analogues: {json.dumps(analogues)}\n"
        f"Live web search & macro headlines: {json.dumps(combined_headlines)}\n"
        f"Active learned rules: {json.dumps(memory.learned_rules[-6:])}\n"
        "Return ONLY valid JSON:\n"
        '{"probable_bias":"BUY|SELL|HOLD","setup_type":"MEAN_REVERSION|BREAKOUT_WATCH|CAUTIOUS_TREND|RANGE_WAIT",'
        '"confidence":0.45,"key_drivers":["..."],"rationale":"short explanation"}'
    )
    try:
      raw = generate_with_fallback(
          rotator,
          prompt=prompt,
          system_instruction=(
              "You are a macro and technical market investigator. When direction "
              "is uncertain or ranging, evaluate range edges, RSI, historical "
              "analogues, central bank/geopolitical/tech drivers, and output "
              "calibrated JSON."
          ),
          temperature=0.25,
          response_json=True,
      )
      parsed = parse_json_safe(raw, {})
      bias = str(parsed.get("probable_bias", fallback_action)).upper()
      bias = (
          "BUY"
          if bias in ("BUY", "LONG")
          else ("SELL" if bias in ("SELL", "SHORT") else "HOLD")
      )
      conf = max(
          0.0,
          min(0.85, round(float(parsed.get("confidence", fallback_conf)), 3)),
      )
      thesis = {
          "probable_bias": bias,
          "setup_type": str(parsed.get("setup_type", thesis["setup_type"])),
          "confidence": conf,
          "key_drivers": list(
              parsed.get("key_drivers") or thesis["key_drivers"]
          )[:5],
          "rationale": str(parsed.get("rationale", "")),
          "analogues_summary": thesis["analogues_summary"],
      }
    except Exception as exc:
      print(f"[Investigation Fallback] {pair}: {exc}", flush=True)

  action = thesis["probable_bias"]
  conf = float(thesis["confidence"])
  rationale = thesis.get("rationale") or ", ".join(thesis["key_drivers"])
  proposals = [
      {
          "agent": "AnalystAgent",
          "action": action,
          "confidence": conf,
          "rationale": rationale,
          "rule_ids": ["R_INVESTIGATE_REGIME"],
      },
      {
          "agent": "RiskManagerAgent",
          "action": action,
          "confidence": (
              max(0.35, round(conf * 0.85, 3)) if action != "HOLD" else 0.25
          ),
          "rationale": rationale,
          "rule_ids": ["R_INVESTIGATE_REGIME"],
      },
      {
          "agent": "PortfolioManagerAgent",
          "action": action,
          "confidence": (
              max(0.35, round(conf * 0.90, 3)) if action != "HOLD" else 0.25
          ),
          "rationale": rationale,
          "rule_ids": ["R_INVESTIGATE_REGIME"],
      },
  ]
  memory.agent_proposals.extend(proposals)
  memory.agent_proposals = memory.agent_proposals[-25:]

  return {
      "pair": pair,
      "regime": regime,
      "thesis": thesis,
      "range_context": range_ctx,
      "proposals": proposals,
  }


def run_researcher_and_analyst(
    rotator: Optional[GeminiKeyRotator],
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    pair: str,
    regime_info: Dict[str, Any],
    df_1h: Optional[pd.DataFrame] = None,
    library: Optional["ProfessorLibraryState"] = None,
    tracker: Optional[ResearcherSurpriseTracker] = None,
    base_headlines: Optional[List[str]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
  """Runs ResearcherAgent + AnalystAgent with live web search and builds agent proposals."""
  range_ctx = build_range_and_rsi_context(pair, df_1h, regime_info)
  research_pack = run_researcher_agent(
      pair=pair,
      regime_info=regime_info,
      memory=memory,
      store=store,
      library=library,
      tracker=tracker,
      base_headlines=base_headlines,
  )
  analyst_prop = run_analyst_agent(
      rotator=rotator,
      memory=memory,
      pair=pair,
      regime_info=regime_info,
      research_pack=research_pack,
      range_ctx=range_ctx,
      use_llm=use_llm,
  )

  action = analyst_prop["action"]
  conf = float(analyst_prop["confidence"])
  rationale = analyst_prop["rationale"]
  shock_elevated = (
      str((research_pack.get("surprise_report") or {}).get("shock_level", ""))
      .upper()
      == "ELEVATED"
  )

  proposals = [
      analyst_prop,
      {
          "agent": "RiskManagerAgent",
          "action": "HOLD" if shock_elevated else action,
          "confidence": (
              0.80
              if shock_elevated
              else (max(0.35, round(conf * 0.85, 3)) if action != "HOLD" else 0.25)
          ),
          "rationale": f"Risk check on {pair}: {rationale}",
          "rule_ids": (
              ["R_URGENT_SURPRISE_RISK"]
              if shock_elevated
              else analyst_prop["rule_ids"]
          ),
      },
      {
          "agent": "PortfolioManagerAgent",
          "action": "HOLD" if shock_elevated else action,
          "confidence": (
              0.78
              if shock_elevated
              else (max(0.35, round(conf * 0.90, 3)) if action != "HOLD" else 0.25)
          ),
          "rationale": f"Allocation view on {pair}: {rationale}",
          "rule_ids": (
              ["R_URGENT_SURPRISE_PORTFOLIO"]
              if shock_elevated
              else analyst_prop["rule_ids"]
          ),
      },
  ]

  memory.agent_proposals.extend(proposals)
  memory.agent_proposals = memory.agent_proposals[-25:]

  return {
      "research": research_pack,
      "analyst": analyst_prop,
      "range_context": range_ctx,
      "proposals": proposals,
  }


# ==============================================================================
# 6. CONSENSUS, SIZING, 60s SL/TP + SHOCK MONITOR & PROFESSOR MENTOR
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
    weighted_num += w * dir_map.get(action, 0.0) * conf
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
        "reason": "no_weights",
        "rule_ids": [],
    }

  score = round(weighted_num / weight_den, 4)
  avg_conf = round(conf_num / weight_den, 4)
  if avg_conf < cfg.min_avg_confidence and abs(score) < cfg.min_weighted_score:
    return {
        "action": "HOLD",
        "score": score,
        "confidence": avg_conf,
        "reason": "below_floor",
        "rule_ids": active_rules,
    }
  if score >= cfg.min_weighted_score:
    return {
        "action": "BUY",
        "score": score,
        "confidence": avg_conf,
        "reason": "weighted_buy",
        "rule_ids": active_rules,
    }
  if score <= -cfg.min_weighted_score:
    return {
        "action": "SELL",
        "score": score,
        "confidence": avg_conf,
        "reason": "weighted_sell",
        "rule_ids": active_rules,
    }
  return {
      "action": "HOLD",
      "score": score,
      "confidence": avg_conf,
      "reason": "neutral",
      "rule_ids": active_rules,
  }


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
  allowed, session_note = SessionAndBlackoutGuard.check_trading_window()
  if not allowed:
    return {"status": "BLOCKED", "reason": session_note, "pair": pair}

  escalations = memory.module_telemetry.get("urgent_risk_escalations") or []
  if escalations and str(escalations[-1].get("pair", "")) == pair:
    return {
        "status": "SKIPPED",
        "reason": "urgent_surprise_pause_new_entries",
        "pair": pair,
    }

  consensus = evaluate_weighted_consensus(proposals, memory, cfg)
  if consensus["action"] == "HOLD":
    return {
        "status": "HOLD",
        "reason": consensus["reason"],
        "pair": pair,
        "consensus": consensus,
    }

  if len(memory.portfolio.positions) >= cfg.max_open_positions:
    return {"status": "SKIPPED", "reason": "max_open_positions", "pair": pair}

  current_open_risk = sum(
      float(p.get("risk_budget_usd", 0.0)) for p in memory.portfolio.positions
  )
  remaining_risk = max(
      0.0,
      memory.portfolio.equity_usd * cfg.max_total_open_risk_pct
      - current_open_risk,
  )
  if remaining_risk <= 1.0:
    return {"status": "SKIPPED", "reason": "open_risk_cap", "pair": pair}

  spot_price = float(regime_info.get("spot_price", 0.0))
  atr_1h = float(regime_info.get("atr_1h", 0.0))
  pip_size = float(regime_info.get("pip_size", 0.0001))
  if spot_price <= 0 or atr_1h <= 0:
    return {"status": "SKIPPED", "reason": "invalid_spot_or_atr", "pair": pair}

  stop_dist = max(atr_1h * cfg.stop_atr_mult, pip_size * 8.0)
  stop_pips = stop_dist / pip_size
  if stop_pips > 0 and (spread_pips / stop_pips) > cfg.max_spread_to_stop_ratio:
    return {"status": "SKIPPED", "reason": "spread_too_wide", "pair": pair}

  conviction_mult = max(0.5, min(1.25, 0.5 + abs(consensus["score"])))
  risk_budget_usd = min(
      memory.portfolio.equity_usd * cfg.base_risk_pct * conviction_mult,
      remaining_risk,
  )
  usd_per_unit = compute_usd_per_price_unit(pair, spot_price)
  units = max(
      100.0, round(risk_budget_usd / (stop_dist * max(usd_per_unit, 1e-8)), 2)
  )
  margin_needed = (units * spot_price * usd_per_unit) / max(
      cfg.leverage_factor, 1.0
  )
  if margin_needed > memory.portfolio.margin_available_usd:
    return {"status": "SKIPPED", "reason": "insufficient_margin", "pair": pair}

  side = consensus["action"]
  tp_dist = stop_dist * (cfg.tp_atr_mult / max(cfg.stop_atr_mult, 1e-6))
  entry_price = spot_price + (
      spread_pips * pip_size if side == "BUY" else -spread_pips * pip_size
  )
  stop_loss = (
      entry_price - stop_dist if side == "BUY" else entry_price + stop_dist
  )
  take_profit = (
      entry_price + tp_dist if side == "BUY" else entry_price - tp_dist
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
      "regime_at_entry": pos.regime_at_entry,
      "status": "OPEN",
      "opened_at": pos.opened_at,
  })
  memory.save(store, stage="TRADE_OPENED")
  return {"status": "OPENED", "position": asdict(pos), "consensus": consensus}


@dataclass
class ProfessorLibraryState:
  dynamic_sources: Dict[str, str] = field(default_factory=dict)
  knowledge_entries: List[Dict[str, Any]] = field(default_factory=list)
  commentator_checks: List[Dict[str, Any]] = field(default_factory=list)
  open_questions: List[Dict[str, Any]] = field(default_factory=list)
  answered_guidance: List[Dict[str, Any]] = field(default_factory=list)
  web_research_cache: List[Dict[str, Any]] = field(default_factory=list)


PROFIT_DECISION_AGENTS: Final[Tuple[str, ...]] = (
    "ResearcherAgent",
    "AnalystAgent",
    "RiskManagerAgent",
    "PortfolioManagerAgent",
    "ExecutorAgent",
)


def ask_professor_question(
    library: ProfessorLibraryState,
    requester: str,
    question: str,
    pair: str = "",
    regime: str = "ALL",
    context: Optional[Dict[str, Any]] = None,
) -> str:
  q_id = f"q_{int(time.time() * 1000)}_{len(library.open_questions) + 1}"
  library.open_questions.append({
      "id": q_id,
      "requester": requester,
      "pair": pair,
      "regime": regime,
      "question": question.strip(),
      "context": context or {},
      "status": "OPEN",
      "asked_at": utc_now(),
  })
  return q_id


def professor_research_web_for_question(
    rotator: Optional[GeminiKeyRotator],
    library: ProfessorLibraryState,
    query: str,
    context: Optional[Dict[str, Any]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
  """Professor searches the live web and optionally uses Gemini Google Search grounding."""
  web_hits = LiveWebResearcher.search_web(query, max_results=6)
  library.web_research_cache.extend(web_hits)
  library.web_research_cache = library.web_research_cache[-60:]

  summary = "; ".join(
      f"{h['title']} ({h['source']})" for h in web_hits[:3]
  ) or "No live web hits returned."

  if use_llm and rotator is not None and not SHUTDOWN_EVENT.is_set():
    prompt = (
        "You are the Professor research mentor. Synthesize live internet search "
        "results to answer a trading question clearly and factually.\n"
        f"Question/Topic: {query}\n"
        f"Context: {json.dumps(context or {})}\n"
        f"Live web search findings: {json.dumps(web_hits)}\n"
        "Give a concise 2-3 sentence empirical takeaway."
    )
    try:
      try:
        ans = generate_with_fallback(
            rotator,
            prompt=prompt,
            system_instruction="Use live web findings to provide factual market research.",
            temperature=0.2,
            response_json=False,
            enable_google_search=True,
        )
      except Exception:
        ans = generate_with_fallback(
            rotator,
            prompt=prompt,
            system_instruction="Synthesize the provided web search findings factually.",
            temperature=0.2,
            response_json=False,
            enable_google_search=False,
        )
      if ans:
        summary = ans.strip()
    except Exception as exc:
      print(f"[Professor Web Research Fallback] {exc}", flush=True)

  return {
      "query": query,
      "hits_count": len(web_hits),
      "web_hits": web_hits,
      "summary": summary,
  }


def professor_check_agents_understanding(
    rotator: Optional[GeminiKeyRotator],
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    library: ProfessorLibraryState,
    recent_proposals: Optional[List[Dict[str, Any]]] = None,
    market_context: Optional[Dict[str, Any]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
  """Checks every profit-decision agent and uses live web research when an agent needs help."""
  proposals = (
      recent_proposals
      if recent_proposals is not None
      else memory.agent_proposals[-10:]
  )
  by_agent: Dict[str, List[Dict[str, Any]]] = {
      name: [] for name in PROFIT_DECISION_AGENTS
  }
  for item in proposals:
    if not isinstance(item, dict):
      continue
    agent_name = str(item.get("agent") or item.get("role") or "")
    if agent_name in by_agent:
      by_agent[agent_name].append(item)

  agents_needing_help: List[Dict[str, Any]] = []
  for agent_name in PROFIT_DECISION_AGENTS:
    items = by_agent[agent_name]
    if not items:
      agents_needing_help.append({
          "agent": agent_name,
          "reason": "no_recent_proposals",
          "avg_confidence": 0.0,
      })
      continue
    confs = [float(x.get("confidence", 0.25)) for x in items]
    avg_conf = round(sum(confs) / len(confs), 3)
    holds = sum(
        1 for x in items if str(x.get("action", "HOLD")).upper() == "HOLD"
    )
    missing_rationale = sum(
        1 for x in items if not str(x.get("rationale", "")).strip()
    )
    if avg_conf < 0.40 or holds == len(items) or missing_rationale > 0:
      reasons: List[str] = []
      if avg_conf < 0.40:
        reasons.append(f"low_confidence({avg_conf})")
      if holds == len(items):
        reasons.append("all_recent_holds")
      if missing_rationale > 0:
        reasons.append("thin_rationale")
      agents_needing_help.append({
          "agent": agent_name,
          "reason": ", ".join(reasons),
          "avg_confidence": avg_conf,
          "latest_sample": items[-1],
      })

  guidance_added = 0
  pair_hint = str((market_context or {}).get("pair", "EURUSD")).replace("=X", "")
  regime_hint = str((market_context or {}).get("regime", "RANGING"))

  for entry in agents_needing_help:
    agent_name = str(entry["agent"])
    reason = str(entry["reason"])
    q_id = ask_professor_question(
        library=library,
        requester=agent_name,
        question=(
            f"Do you need help understanding {pair_hint} ({regime_hint})? Trigger: {reason}."
        ),
        pair=pair_hint,
        regime=regime_hint,
        context={"audit": entry, "market_context": market_context or {}},
    )

    web_research = professor_research_web_for_question(
        rotator=rotator,
        library=library,
        query=f"{pair_hint} forex macro drivers {regime_hint}",
        context={"agent": agent_name, "reason": reason, "market": market_context or {}},
        use_llm=use_llm,
    )
    guidance_text = web_research["summary"]

    for q in reversed(library.open_questions):
      if q.get("id") == q_id:
        q["status"] = "ANSWERED"
        q["answered_at"] = utc_now()
        break

    library.answered_guidance.append({
        "question_id": q_id,
        "requester": agent_name,
        "reason": reason,
        "web_hits_used": web_research["hits_count"],
        "guidance": guidance_text,
        "created_at": utc_now(),
    })
    library.answered_guidance = library.answered_guidance[-50:]
    guidance_added += 1

    rule_line = f"[PROF_MENTOR][{agent_name}] {guidance_text[:160]}"
    if rule_line not in memory.learned_rules:
      memory.learned_rules.append(rule_line)
      memory.learned_rules = memory.learned_rules[-12:]

  memory.module_telemetry["professor_agent_audit"] = {
      "checked_agents": list(PROFIT_DECISION_AGENTS),
      "flagged_agents": [a["agent"] for a in agents_needing_help],
      "guidance_added": guidance_added,
      "last_audit_utc": utc_now(),
  }
  memory.save(store, stage="PROFESSOR_AGENT_AUDIT")
  return {
      "checked_agents": list(PROFIT_DECISION_AGENTS),
      "flagged_agents": [a["agent"] for a in agents_needing_help],
      "guidance_added": guidance_added,
  }


def run_professor_learning_step(
    rotator: GeminiKeyRotator,
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    library: Optional[ProfessorLibraryState] = None,
    market_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
  prompt = (
      "You are the Professor review agent for a multi-agent FX bot.\n"
      f"Agent weights: {json.dumps(memory.agent_weights)}\n"
      f"Recent trades: {json.dumps(memory.portfolio.trade_history[-15:])}\n"
      "Return ONLY JSON:\n"
      '{"weight_deltas":{"AnalystAgent":0.0,"RiskManagerAgent":0.0,"PortfolioManagerAgent":0.0},'
      '"new_rules":[{"id":"R_...","regime":"ALL","rule":"short rule"}]}'
  )
  raw = generate_with_fallback(
      rotator, prompt=prompt, temperature=0.2, response_json=True
  )
  parsed = parse_json_safe(raw, {"weight_deltas": {}, "new_rules": []})

  deltas = parsed.get("weight_deltas") or {}
  for agent_name in list(memory.agent_weights.keys()):
    delta = max(-0.05, min(0.05, float(deltas.get(agent_name, 0.0) or 0.0)))
    memory.agent_weights[agent_name] = max(
        0.5, min(1.5, round(memory.agent_weights[agent_name] + delta, 3))
    )

  for idx, item in enumerate((parsed.get("new_rules") or [])[:2]):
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
    }
    formatted = f"[{rule_id}][{regime_tag}] {rule_text}"
    if formatted not in memory.learned_rules:
      memory.learned_rules.append(formatted)

  memory.learned_rules = memory.learned_rules[-12:]
  memory.save(store, stage="PROFESSOR_UPDATED")

  if library is not None:
    professor_check_agents_understanding(
        rotator=rotator,
        memory=memory,
        store=store,
        library=library,
        market_context=market_context,
        use_llm=True,
    )

  return {
      "agent_weights": dict(memory.agent_weights),
      "learned_rules": list(memory.learned_rules),
  }


def professor_absorb_and_answer_tick(
    rotator: Optional[GeminiKeyRotator],
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    library: ProfessorLibraryState,
    headlines: Optional[List[str]] = None,
    price_context: Optional[Dict[str, Any]] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
  """Pulls live web feeds + searches the internet to answer open agent questions."""
  live_feeds = (
      headlines
      if headlines is not None
      else LiveWebResearcher.fetch_watchlist_headlines(
          dynamic_sources=library.dynamic_sources, max_feeds=12
      )
  )
  pending = [q for q in library.open_questions if q.get("status") == "OPEN"]
  q_to_answer = pending[0] if pending else None

  web_answer_pack: Optional[Dict[str, Any]] = None
  if q_to_answer is not None:
    web_answer_pack = professor_research_web_for_question(
        rotator=rotator,
        library=library,
        query=str(q_to_answer.get("question", "")),
        context=q_to_answer.get("context"),
        use_llm=use_llm,
    )
    q_to_answer["status"] = "ANSWERED"
    q_to_answer["answered_at"] = utc_now()
    library.answered_guidance.append({
        "question_id": q_to_answer["id"],
        "requester": q_to_answer["requester"],
        "question": q_to_answer["question"],
        "answer": web_answer_pack["summary"],
        "web_hits_used": web_answer_pack["hits_count"],
        "created_at": utc_now(),
    })
    library.answered_guidance = library.answered_guidance[-50:]

  top_headlines = live_feeds[:10]
  entry: Dict[str, Any] = {
      "timestamp": utc_now(),
      "sources_count": len(SOURCES_40) + len(library.dynamic_sources),
      "headlines_sampled": top_headlines[:5],
      "price_context": price_context or {},
  }

  if (
      use_llm
      and rotator is not None
      and not SHUTDOWN_EVENT.is_set()
      and top_headlines
  ):
    prompt = (
        "You are the Professor living library for an FX trading bot.\n"
        f"Live web headlines: {json.dumps(top_headlines)}\n"
        f"Market context: {json.dumps(price_context or {})}\n"
        'Return ONLY JSON: {"knowledge_note":"...","commentator_verdict":"SUPPORTED|MIXED|UNVERIFIED|CONTRASTED","rule_tag":"ALL"}'
    )
    try:
      raw = generate_with_fallback(
          rotator, prompt=prompt, temperature=0.25, response_json=True
      )
      parsed = parse_json_safe(raw, {})
      note = str(parsed.get("knowledge_note", "")).strip()
      verdict = str(parsed.get("commentator_verdict", "UNVERIFIED")).upper()
      rule_tag = str(parsed.get("rule_tag", "ALL")).upper()

      if note:
        entry["note"] = note
        library.knowledge_entries.append(entry)
        library.knowledge_entries = library.knowledge_entries[-100:]
        formatted = f"[PROF_LIB][{rule_tag}] {note[:160]}"
        if formatted not in memory.learned_rules:
          memory.learned_rules.append(formatted)
          memory.learned_rules = memory.learned_rules[-12:]
      library.commentator_checks.append({
          "timestamp": utc_now(),
          "headline": top_headlines[0],
          "verdict": verdict,
      })
      library.commentator_checks = library.commentator_checks[-100:]
    except Exception as exc:
      print(f"[Professor Library Warning] {exc}", flush=True)
  elif top_headlines:
    entry["note"] = top_headlines[0]
    library.knowledge_entries.append(entry)
    library.knowledge_entries = library.knowledge_entries[-100:]

  memory.module_telemetry["professor_web_research"] = {
      "live_headlines_fetched": len(live_feeds),
      "web_cache_size": len(library.web_research_cache),
      "answered_questions": len(library.answered_guidance),
      "last_run_utc": utc_now(),
  }
  memory.save(store, stage="PROFESSOR_LIBRARY_TICK")
  return {
      "answered": 1 if web_answer_pack is not None else 0,
      "headlines_fetched": len(live_feeds),
      "library_size": len(library.knowledge_entries),
  }


def start_professor_background_worker(
    rotator: Optional[GeminiKeyRotator],
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    library: ProfessorLibraryState,
    interval_sec: int = PROFESSOR_LIBRARY_INTERVAL_SEC,
    use_llm: bool = True,
) -> threading.Thread:
  def _worker() -> None:
    while not SHUTDOWN_EVENT.is_set():
      try:
        professor_absorb_and_answer_tick(
            rotator=rotator,
            memory=memory,
            store=store,
            library=library,
            use_llm=use_llm,
        )
      except Exception as exc:
        print(f"[Professor Thread Warning] {exc}", flush=True)
      _interruptible_sleep(interval_sec)

  t = threading.Thread(target=_worker, name="ProfessorLibraryThread", daemon=True)
  t.start()
  return t


def fast_monitor_tick(
    memory: EcosystemMemory,
    store: DecentralizedStateStore,
    latest_prices: Dict[str, float],
) -> Dict[str, Any]:
  """60s monitor: tightens stops on urgent surprise escalations and checks SL/TP exits."""
  memory.portfolio.ensure_current_session()
  escalations = list(memory.module_telemetry.get("urgent_risk_escalations") or [])
  urgent_pairs_tighten: Set[str] = set()
  for esc in escalations[-5:]:
    if esc.get("tighten_stops"):
      urgent_pairs_tighten.add(str(esc.get("pair", "")))

  remaining: List[Dict[str, Any]] = []
  closed: List[Dict[str, Any]] = []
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

    # RiskManager/PortfolioManager protective stop tightening on sudden surprise
    if pair in urgent_pairs_tighten and price > 0:
      if side == "BUY":
        tight_sl = round(min(price * 0.9985, entry), 6)
        if sl <= 0 or tight_sl > sl:
          sl = tight_sl
          pos["stop_loss"] = sl
      else:
        tight_sl = round(max(price * 1.0015, entry), 6)
        if sl <= 0 or tight_sl < sl:
          sl = tight_sl
          pos["stop_loss"] = sl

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
      closed.append({
          "position_id": pos.get("position_id"),
          "pair": pair,
          "side": side,
          "exit_price": exit_price,
          "realized_pnl": round(realized, 2),
          "exit_reason": exit_reason,
          "regime_at_entry": pos.get("regime_at_entry", "RANGING"),
          "status": "CLOSED",
          "closed_at": utc_now(),
      })
    else:
      unrealized_pnl += pnl
      remaining.append(pos)

  if closed:
    memory.portfolio.positions = remaining
    memory.portfolio.trade_history.extend(closed)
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
      open_positions_count=len(remaining),
  )
  if closed:
    memory.save(store, stage="SL_TP_EXIT")

  return {
      "open_positions": len(remaining),
      "closed_count": len(closed),
      "unrealized_pnl": round(unrealized_pnl, 2),
      "equity_usd": memory.portfolio.equity_usd,
  }


def install_graceful_shutdown_handlers(
    on_shutdown: Optional[Callable[[], None]] = None,
) -> None:
  def _handle_sig(signum: int, _frame: Any) -> None:
    print(f"[Shutdown] Signal {signum} received; exiting cleanly...", flush=True)
    SHUTDOWN_EVENT.set()
    if on_shutdown is not None:
      try:
        on_shutdown()
      except Exception:
        pass

  signal.signal(signal.SIGTERM, _handle_sig)
  signal.signal(signal.SIGINT, _handle_sig)


def run_agent_loop(
    pairs: Optional[List[str]] = None,
    enable_llm: bool = False,
) -> None:
  watchlist = pairs or ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
  store = DecentralizedStateStore(namespace="live", fallback_file=MEMORY_FILE)
  memory = EcosystemMemory.load(store)
  library = ProfessorLibraryState()
  surprise_tracker = ResearcherSurpriseTracker()
  classifier = RegimeClassificationModule()
  cfg = TradeExecutionConfig()
  rotator = get_gemini_rotator() if enable_llm else None

  install_graceful_shutdown_handlers(
      lambda: (memory.save(store, stage="SHUTDOWN"), store.close_connections())
  )
  start_professor_background_worker(
      rotator=rotator,
      memory=memory,
      store=store,
      library=library,
      interval_sec=PROFESSOR_LIBRARY_INTERVAL_SEC,
      use_llm=enable_llm,
  )

  last_fast_ts = 0.0
  last_debate_ts = 0.0

  while not SHUTDOWN_EVENT.is_set():
    now_mono = time.monotonic()

    if now_mono - last_fast_ts >= FAST_MONITOR_INTERVAL_SEC:
      last_fast_ts = now_mono
      latest_prices = {
          str(p.get("pair")): float(p.get("entry_price", 0.0))
          for p in memory.portfolio.positions
          if p.get("pair")
      }
      fast_monitor_tick(memory, store, latest_prices)

    if now_mono - last_debate_ts >= FULL_DEBATE_INTERVAL_SEC:
      last_debate_ts = now_mono
      live_headlines = LiveWebResearcher.fetch_watchlist_headlines(
          dynamic_sources=library.dynamic_sources, max_feeds=10
      )
      last_regime: Dict[str, Any] = {}
      for pair in watchlist:
        if SHUTDOWN_EVENT.is_set():
          break
        regime_info = classifier.classify_multi_timeframe(
            pair=pair, df_1h=None, df_4h=None, df_15m=None
        )
        last_regime = regime_info

        agent_run = run_researcher_and_analyst(
            rotator=rotator,
            memory=memory,
            store=store,
            pair=pair,
            regime_info=regime_info,
            df_1h=None,
            library=library,
            tracker=surprise_tracker,
            base_headlines=live_headlines,
            use_llm=enable_llm,
        )
        proposals = agent_run["proposals"]

        if str(regime_info.get("regime", "RANGING")) in (
            "RANGING",
            "HIGH_VOL",
        ):
          inv = investigate_uncertain_market(
              rotator=rotator,
              memory=memory,
              pair=pair,
              regime_info=regime_info,
              df_1h=None,
              headlines=agent_run["research"]["headlines"],
              use_llm=enable_llm,
          )
          proposals = inv["proposals"]

        outcome = execute_if_approved(
            memory=memory,
            store=store,
            regime_info=regime_info,
            proposals=proposals,
            cfg=cfg,
        )
        print(
            f"[Cycle] {pair} -> {outcome.get('status')}"
            f" ({outcome.get('reason', '')})",
            flush=True,
        )

      if enable_llm and rotator is not None:
        try:
          run_professor_learning_step(
              rotator,
              memory,
              store,
              library=library,
              market_context=last_regime,
          )
        except Exception as exc:
          print(f"[Professor Warning] {exc}", flush=True)

    _interruptible_sleep(5.0)


if __name__ == "__main__":
  run_agent_loop(enable_llm=False)
