"""
News Sentiment Analyzer — scrapes crypto news from multiple RSS feeds
and news APIs, applies NLP sentiment analysis using FinBERT and VADER,
aggregates into a per-symbol and market-wide sentiment score.

Sources:
  - CoinDesk RSS feed
  - CoinTelegraph RSS feed
  - Decrypt RSS feed
  - Cointelegraph, CryptoNews, BitcoinMagazine RSS
  - NewsAPI.org (requires API key)
  - CryptoPanic API (free tier)

NLP pipeline:
  1. feedparser / newspaper3k for article text
  2. FinBERT (ProsusAI/finbert) for financial sentiment
  3. VADER for fast rule-based sentiment
  4. Weighted ensemble of both
  5. Named entity recognition to map articles → symbols
"""

import time
import threading
import hashlib
import re
import json
from datetime import datetime, timezone, timedelta
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger
from core import config_manager as cfg
from database.db_manager import save_sentiment

log = get_logger("news_analyzer")

# Optional imports with graceful fallback
try:
    import feedparser
    _FEEDPARSER = True
except ImportError:
    _FEEDPARSER = False
    log.warning("feedparser not installed — RSS scraping disabled")

try:
    import requests
    _REQUESTS = True
except ImportError:
    _REQUESTS = False

try:
    from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch
    _TRANSFORMERS = True
except ImportError:
    _TRANSFORMERS = False
    log.warning("transformers not installed — FinBERT disabled, using VADER only")

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = True
except ImportError:
    _VADER = False
    log.warning("vaderSentiment not installed — VADER disabled")

try:
    import newspaper
    _NEWSPAPER = True
except ImportError:
    _NEWSPAPER = False


# News sources (RSS feeds)
RSS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
    "https://bitcoinmagazine.com/feed",
    "https://cryptonews.com/news/feed/",
    "https://cryptopotato.com/feed/",
    "https://ambcrypto.com/feed/",
    "https://beincrypto.com/feed/",
    "https://thedefiant.io/feed",
    "https://www.theblockcrypto.com/rss.xml",
]

# Keyword → symbol mapping for NER (Named Entity Recognition)
CRYPTO_KEYWORDS = {
    "bitcoin":    "BTCUSDT",
    "btc":        "BTCUSDT",
    "ethereum":   "ETHUSDT",
    "eth":        "ETHUSDT",
    "bnb":        "BNBUSDT",
    "binance":    "BNBUSDT",
    "solana":     "SOLUSDT",
    "sol":        "SOLUSDT",
    "xrp":        "XRPUSDT",
    "ripple":     "XRPUSDT",
    "cardano":    "ADAUSDT",
    "ada":        "ADAUSDT",
    "dogecoin":   "DOGEUSDT",
    "doge":       "DOGEUSDT",
    "avalanche":  "AVAXUSDT",
    "avax":       "AVAXUSDT",
    "polkadot":   "DOTUSDT",
    "dot":        "DOTUSDT",
    "chainlink":  "LINKUSDT",
    "link":       "LINKUSDT",
    "polygon":    "MATICUSDT",
    "matic":      "MATICUSDT",
    "litecoin":   "LTCUSDT",
    "ltc":        "LTCUSDT",
    "uniswap":    "UNIUSDT",
    "uni":        "UNIUSDT",
    "aave":       "AAVEUSDT",
    "pepe":       "PEPEUSDT",
    "shib":       "SHIBUSDT",
    "shiba":      "SHIBUSDT",
    "atom":       "ATOMUSDT",
    "cosmos":     "ATOMUSDT",
}


class Article:
    """Parsed and scored news article."""
    def __init__(self):
        self.id:            str = ""
        self.title:         str = ""
        self.text:          str = ""
        self.url:           str = ""
        self.source:        str = ""
        self.published_at:  str = ""
        self.sentiment:     float = 0.0   # -1 to +1
        self.confidence:    float = 0.0
        self.symbols:       List[str] = []
        self.is_processed:  bool = False


class FinBERTSentiment:
    """Lazy-loaded FinBERT sentiment pipeline."""

    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._instance is None and _TRANSFORMERS:
                try:
                    log.info("Loading FinBERT model (ProsusAI/finbert)...")
                    cls._instance = hf_pipeline(
                        "text-classification",
                        model="ProsusAI/finbert",
                        tokenizer="ProsusAI/finbert",
                        device=-1,          # CPU to avoid VRAM conflict with trading models
                        return_all_scores=True,
                        truncation=True,
                        max_length=512,
                    )
                    log.info("FinBERT loaded successfully")
                except Exception as e:
                    log.error(f"FinBERT load failed: {e}")
                    cls._instance = None
        return cls._instance


class NewsAnalyzer:
    """
    Continuously scrapes, parses, and sentiment-scores crypto news.
    Provides per-symbol sentiment scores to strategies and dashboard.
    """

    def __init__(self):
        self._lock      = threading.Lock()
        self._articles: List[Article] = []
        self._seen_ids: set = set()
        self._symbol_sentiment: Dict[str, Dict] = defaultdict(lambda: {
            "score":       0.0,
            "count":       0,
            "bullish":     0,
            "bearish":     0,
            "neutral":     0,
            "last_update": None,
        })
        self._market_sentiment = {"score": 0.0, "count": 0, "last_update": None}
        self._running   = False
        self._thread:   Optional[threading.Thread] = None

        self._fetch_interval = cfg.get("sentiment.news_fetch_interval_seconds", 300)
        self._max_article_age_hours = cfg.get("sentiment.max_article_age_hours", 24)
        # Credentials — read from credentials.yaml (cfg.cred), fall back to config.yaml
        self._news_api_key    = cfg.cred("newsapi.api_key",      "") or cfg.get("sentiment.newsapi_key",     "")
        self._cryptopanic_key = cfg.cred("cryptopanic.api_key",  "") or cfg.get("sentiment.cryptopanic_key", "")

        # VADER
        self._vader = SentimentIntensityAnalyzer() if _VADER else None

        # Article weight by recency (newer = higher weight)
        self._recency_half_life_hours = 6.0

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._fetch_loop, daemon=True, name="news_analyzer")
        self._thread.start()
        log.info("News analyzer started")

    def stop(self) -> None:
        self._running = False

    def get_symbol_sentiment(self, symbol: str) -> Dict:
        """
        Returns sentiment dict for a symbol:
          score: -1 to +1 (bearish to bullish)
          count: number of recent articles
          bullish/bearish/neutral: counts
        """
        with self._lock:
            s = dict(self._symbol_sentiment.get(symbol, {}))
        if not s:
            return {"score": 0.0, "count": 0, "bullish": 0, "bearish": 0, "neutral": 0}
        return s

    def get_market_sentiment(self) -> Dict:
        with self._lock:
            return dict(self._market_sentiment)

    def get_sentiment_score(self, symbol: str) -> float:
        """Quick accessor: returns -1 to +1 score for a symbol."""
        return self.get_symbol_sentiment(symbol).get("score", 0.0)

    def get_recent_articles(self, symbol: Optional[str] = None, limit: int = 20) -> List[Dict]:
        with self._lock:
            arts = [a for a in self._articles if not symbol or symbol in a.symbols]
            arts = sorted(arts, key=lambda a: a.published_at, reverse=True)[:limit]
        return [{
            "title":        a.title,
            "url":          a.url,
            "source":       a.source,
            "sentiment":    a.sentiment,
            "confidence":   a.confidence,
            "symbols":      a.symbols,
            "published_at": a.published_at,
        } for a in arts]

    # ── Fetch loop ─────────────────────────────────────────────────────────────

    def _fetch_loop(self) -> None:
        while self._running:
            try:
                self._fetch_and_process()
                self._update_aggregated_sentiment()
                self._prune_old_articles()
            except Exception as e:
                log.error(f"News fetch error: {e}", exc_info=True)
            time.sleep(self._fetch_interval)

    def _fetch_and_process(self) -> None:
        new_articles = []

        # RSS feeds
        if _FEEDPARSER:
            for feed_url in RSS_FEEDS:
                try:
                    new_articles += self._fetch_rss(feed_url)
                except Exception as e:
                    log.debug(f"RSS error {feed_url}: {e}")

        # CryptoPanic API
        if self._cryptopanic_key and _REQUESTS:
            try:
                new_articles += self._fetch_cryptopanic()
            except Exception as e:
                log.debug(f"CryptoPanic error: {e}")

        # NewsAPI
        if self._news_api_key and _REQUESTS:
            try:
                new_articles += self._fetch_newsapi()
            except Exception as e:
                log.debug(f"NewsAPI error: {e}")

        # Deduplicate and score
        for article in new_articles:
            if article.id in self._seen_ids:
                continue
            self._seen_ids.add(article.id)
            self._score_article(article)
            with self._lock:
                self._articles.append(article)

        if new_articles:
            log.debug(f"Fetched {len(new_articles)} articles, {len(self._articles)} total cached")

    def _fetch_rss(self, url: str) -> List[Article]:
        feed = feedparser.parse(url)
        articles = []
        domain = re.sub(r"https?://([^/]+).*", r"\1", url)

        for entry in feed.entries[:20]:
            art = Article()
            art.title  = getattr(entry, "title", "")
            art.url    = getattr(entry, "link", "")
            art.source = domain
            art.text   = getattr(entry, "summary", "") or art.title
            published  = getattr(entry, "published", "") or getattr(entry, "updated", "")
            art.published_at = self._parse_date(published)

            if not self._is_recent(art.published_at):
                continue

            art.id = hashlib.md5(art.url.encode()).hexdigest()
            art.symbols = self._extract_symbols(art.title + " " + art.text)
            articles.append(art)

        return articles

    def _fetch_cryptopanic(self) -> List[Article]:
        if not _REQUESTS:
            return []
        url = f"https://cryptopanic.com/api/v1/posts/?auth_token={self._cryptopanic_key}&public=true&kind=news"
        resp = requests.get(url, timeout=10)
        if resp.status_code != 200:
            return []
        data = resp.json()
        articles = []
        for item in data.get("results", []):
            art = Article()
            art.title  = item.get("title", "")
            art.url    = item.get("url", "")
            art.source = "cryptopanic"
            art.text   = art.title
            art.published_at = item.get("published_at", "")
            if not self._is_recent(art.published_at):
                continue
            art.id     = hashlib.md5(art.url.encode()).hexdigest()
            # CryptoPanic sometimes has votes for bullish/bearish
            votes = item.get("votes", {})
            positive = votes.get("positive", 0)
            negative = votes.get("negative", 0)
            if positive + negative > 0:
                art.sentiment   = (positive - negative) / (positive + negative)
                art.confidence  = min(1.0, (positive + negative) / 20)
                art.is_processed = True
            art.symbols = self._extract_symbols(art.title)
            if item.get("currencies"):
                for c in item["currencies"]:
                    sym = c.get("code", "").upper() + "USDT"
                    if sym not in art.symbols:
                        art.symbols.append(sym)
            articles.append(art)
        return articles

    def _fetch_newsapi(self) -> List[Article]:
        if not _REQUESTS:
            return []
        params = {
            "q":        "crypto OR bitcoin OR ethereum",
            "language": "en",
            "sortBy":   "publishedAt",
            "pageSize": 30,
            "apiKey":   self._news_api_key,
        }
        resp = requests.get("https://newsapi.org/v2/everything", params=params, timeout=10)
        if resp.status_code != 200:
            return []
        data = resp.json()
        articles = []
        for item in data.get("articles", []):
            art = Article()
            art.title  = item.get("title", "") or ""
            art.url    = item.get("url", "")
            art.source = item.get("source", {}).get("name", "newsapi")
            art.text   = (item.get("description", "") or "") + " " + (item.get("content", "") or "")
            art.published_at = item.get("publishedAt", "")
            if not self._is_recent(art.published_at):
                continue
            art.id     = hashlib.md5(art.url.encode()).hexdigest()
            art.symbols = self._extract_symbols(art.title + " " + art.text)
            articles.append(art)
        return articles

    # ── Sentiment scoring ──────────────────────────────────────────────────────

    def _score_article(self, article: Article) -> None:
        if article.is_processed:
            return

        text = (article.title + " " + article.text[:512]).strip()
        if not text:
            return

        finbert_score  = None
        finbert_conf   = 0.0
        vader_score    = None
        vader_conf     = 0.0

        # FinBERT
        finbert = FinBERTSentiment.get()
        if finbert:
            try:
                results = finbert(text[:512])
                # results is list of [{"label": "positive"/"negative"/"neutral", "score": float}]
                if results and isinstance(results[0], list):
                    results = results[0]
                label_scores = {r["label"].lower(): r["score"] for r in results}
                pos = label_scores.get("positive", 0)
                neg = label_scores.get("negative", 0)
                neu = label_scores.get("neutral", 0)
                # Score: +1 = fully positive, -1 = fully negative
                finbert_score = pos - neg
                finbert_conf  = max(pos, neg, neu)
            except Exception as e:
                log.debug(f"FinBERT error: {e}")

        # VADER
        if self._vader:
            try:
                vs = self._vader.polarity_scores(text)
                vader_score = vs["compound"]
                vader_conf  = max(abs(vs["pos"]), abs(vs["neg"])) + vs.get("compound", 0) * 0.1
                vader_conf  = min(1.0, vader_conf)
            except Exception as e:
                log.debug(f"VADER error: {e}")

        # Ensemble
        if finbert_score is not None and vader_score is not None:
            article.sentiment  = 0.7 * finbert_score + 0.3 * vader_score
            article.confidence = 0.7 * finbert_conf  + 0.3 * vader_conf
        elif finbert_score is not None:
            article.sentiment  = finbert_score
            article.confidence = finbert_conf
        elif vader_score is not None:
            article.sentiment  = vader_score
            article.confidence = vader_conf
        else:
            article.sentiment  = 0.0
            article.confidence = 0.0

        article.sentiment   = float(max(-1.0, min(1.0, article.sentiment)))
        article.confidence  = float(max(0.0, min(1.0, article.confidence)))
        article.is_processed = True

    def _update_aggregated_sentiment(self) -> None:
        """
        Recompute per-symbol and market-wide sentiment from all recent articles.
        Uses recency-weighted averaging.
        """
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=self._max_article_age_hours)
        half_life = self._recency_half_life_hours * 3600  # seconds

        symbol_data: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
        # (weight, sentiment, confidence)
        market_data: List[Tuple[float, float]] = []

        with self._lock:
            arts = list(self._articles)

        for art in arts:
            if not art.is_processed:
                continue
            try:
                pub = datetime.fromisoformat(art.published_at.replace("Z", "+00:00"))
                if pub.tzinfo is None:
                    pub = pub.replace(tzinfo=timezone.utc)
                if pub < cutoff:
                    continue
                age_seconds = (now - pub).total_seconds()
                weight = float(np.exp(-age_seconds / half_life)) if half_life > 0 else 1.0
            except Exception:
                weight = 0.5

            w = weight * art.confidence if art.confidence > 0.1 else weight * 0.3
            market_data.append((w, art.sentiment))

            for sym in art.symbols:
                symbol_data[sym].append((w, art.sentiment, art.confidence))

        # Update market sentiment
        if market_data:
            total_w = sum(w for w, _ in market_data)
            if total_w > 0:
                score = sum(w * s for w, s in market_data) / total_w
            else:
                score = 0.0
            with self._lock:
                self._market_sentiment = {
                    "score":       round(score, 4),
                    "count":       len(market_data),
                    "last_update": now.isoformat(),
                }

        # Update per-symbol sentiment
        new_sym_sent = {}
        for sym, data in symbol_data.items():
            total_w = sum(w for w, _, _ in data)
            if total_w > 0:
                score = sum(w * s for w, s, _ in data) / total_w
            else:
                score = 0.0
            bullish = sum(1 for _, s, _ in data if s > 0.1)
            bearish = sum(1 for _, s, _ in data if s < -0.1)
            neutral = len(data) - bullish - bearish
            new_sym_sent[sym] = {
                "score":       round(score, 4),
                "count":       len(data),
                "bullish":     bullish,
                "bearish":     bearish,
                "neutral":     neutral,
                "last_update": now.isoformat(),
            }

        with self._lock:
            for sym, v in new_sym_sent.items():
                self._symbol_sentiment[sym] = v

        # Persist to DB (sampled, not every article)
        try:
            ms = self._market_sentiment.get("score", 0.0)
            save_sentiment(
                source="news_aggregate",
                symbol=None,
                score=ms,
                details={"market": self._market_sentiment, "symbols": dict(new_sym_sent)},
            )
        except Exception:
            pass

    def _prune_old_articles(self) -> None:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self._max_article_age_hours * 2)
        with self._lock:
            before = len(self._articles)
            self._articles = [
                a for a in self._articles
                if self._is_recent(a.published_at, cutoff)
            ]
            pruned = before - len(self._articles)
        if pruned:
            log.debug(f"Pruned {pruned} old articles")

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _extract_symbols(self, text: str) -> List[str]:
        text_lower = text.lower()
        found = []
        for keyword, symbol in CRYPTO_KEYWORDS.items():
            pattern = r"\b" + re.escape(keyword) + r"\b"
            if re.search(pattern, text_lower):
                if symbol not in found:
                    found.append(symbol)
        return found

    def _parse_date(self, date_str: str) -> str:
        if not date_str:
            return datetime.now(timezone.utc).isoformat()
        try:
            # feedparser gives struct_time
            import email.utils
            parsed = email.utils.parsedate_to_datetime(date_str)
            return parsed.isoformat()
        except Exception:
            pass
        try:
            return datetime.fromisoformat(date_str.replace("Z", "+00:00")).isoformat()
        except Exception:
            return datetime.now(timezone.utc).isoformat()

    def _is_recent(self, date_str: str, cutoff: Optional[datetime] = None) -> bool:
        if cutoff is None:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=self._max_article_age_hours)
        try:
            pub = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            if pub.tzinfo is None:
                pub = pub.replace(tzinfo=timezone.utc)
            return pub >= cutoff
        except Exception:
            return True


# Module-level instance
import numpy as np
_news_analyzer_instance: Optional[NewsAnalyzer] = None
_news_lock = threading.Lock()


def get_news_analyzer() -> NewsAnalyzer:
    global _news_analyzer_instance
    with _news_lock:
        if _news_analyzer_instance is None:
            _news_analyzer_instance = NewsAnalyzer()
    return _news_analyzer_instance
