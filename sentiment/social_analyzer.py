"""
Social Media Sentiment Analyzer — fetches and analyzes crypto sentiment
from Twitter/X and Reddit using VADER + TextBlob for NLP.

Sources:
  - Reddit: r/CryptoCurrency, r/Bitcoin, r/ethereum, r/solana, r/altcoin
    (via PRAW or public JSON API without key)
  - Twitter/X: crypto keyword search (requires Bearer Token)
  - StockTwits: public API, no key required

NLP:
  - VADER: fast rule-based, great for short informal text
  - TextBlob: polarity + subjectivity
  - Weighted ensemble

Social signals fed into:
  - strategies/sentiment_based/sentiment_strategies.py (SentimentMomentumStrategy)
  - dashboard AI sentiment panel
"""

import time
import threading
import re
import json
import hashlib
from datetime import datetime, timezone, timedelta
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger
from core import config_manager as cfg
from database.db_manager import save_sentiment
from sentiment.news_analyzer import CRYPTO_KEYWORDS

log = get_logger("social_analyzer")

try:
    import requests
    _REQUESTS = True
except ImportError:
    _REQUESTS = False

try:
    import praw
    _PRAW = True
except ImportError:
    _PRAW = False
    log.warning("praw not installed — using Reddit public JSON API fallback")

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = True
except ImportError:
    _VADER = False

try:
    from textblob import TextBlob
    _TEXTBLOB = True
except ImportError:
    _TEXTBLOB = False


REDDIT_SUBREDDITS = [
    "CryptoCurrency",
    "Bitcoin",
    "ethereum",
    "solana",
    "altcoin",
    "CryptoMarkets",
    "defi",
    "binance",
]

TWITTER_QUERIES = [
    "crypto",
    "bitcoin",
    "ethereum",
    "solana",
    "btc",
    "eth",
    "altcoin",
    "cryptotrading",
]


class SocialPost:
    """A single social media post with sentiment."""
    def __init__(self):
        self.id:            str = ""
        self.text:          str = ""
        self.source:        str = ""
        self.author:        str = ""
        self.score:         int = 0     # upvotes/likes
        self.published_at:  str = ""
        self.sentiment:     float = 0.0
        self.subjectivity:  float = 0.5
        self.symbols:       List[str] = []
        self.is_processed:  bool = False


class SocialAnalyzer:
    """
    Continuously fetches social media posts and computes
    sentiment signals for each crypto symbol.
    """

    def __init__(self):
        self._lock      = threading.Lock()
        self._posts:    List[SocialPost] = []
        self._seen_ids: set = set()
        self._symbol_sentiment: Dict[str, Dict] = defaultdict(lambda: {
            "score":        0.0,
            "count":        0,
            "bullish":      0,
            "bearish":      0,
            "neutral":      0,
            "avg_score":    0,    # avg upvotes
            "last_update":  None,
        })
        self._market_sentiment: Dict = {
            "score":      0.0,
            "count":      0,
            "momentum":   0.0,  # trend in sentiment over last N windows
            "last_update": None,
        }
        self._sentiment_history: List[Tuple[datetime, float]] = []  # (time, score) for momentum

        self._running   = False
        self._thread:   Optional[threading.Thread] = None

        self._fetch_interval = cfg.get("sentiment.social_fetch_interval_seconds", 600)
        self._max_post_age_hours = cfg.get("sentiment.max_post_age_hours", 12)
        self._recency_half_life_hours = 3.0

        # Credentials — read from credentials.yaml (cfg.cred), fall back to config.yaml
        self._reddit_client_id = cfg.cred("reddit.client_id",     "") or cfg.get("sentiment.reddit_client_id",     "")
        self._reddit_secret    = cfg.cred("reddit.client_secret",  "") or cfg.get("sentiment.reddit_client_secret",  "")
        self._twitter_bearer   = cfg.cred("twitter.bearer_token",  "") or cfg.get("sentiment.twitter_bearer_token",  "")

        # NLP
        self._vader = SentimentIntensityAnalyzer() if _VADER else None

        # Reddit client
        self._reddit = None
        if _PRAW and self._reddit_client_id and self._reddit_secret:
            try:
                self._reddit = praw.Reddit(
                    client_id=self._reddit_client_id,
                    client_secret=self._reddit_secret,
                    user_agent="crypto_bot/1.0",
                )
                log.info("Reddit PRAW client initialized")
            except Exception as e:
                log.warning(f"PRAW init failed: {e}")

    # ── Public API ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._fetch_loop, daemon=True, name="social_analyzer")
        self._thread.start()
        log.info("Social analyzer started")

    def stop(self) -> None:
        self._running = False

    def get_symbol_sentiment(self, symbol: str) -> Dict:
        with self._lock:
            return dict(self._symbol_sentiment.get(symbol, {
                "score": 0.0, "count": 0, "bullish": 0, "bearish": 0, "neutral": 0
            }))

    def get_market_sentiment(self) -> Dict:
        with self._lock:
            return dict(self._market_sentiment)

    def get_sentiment_score(self, symbol: str) -> float:
        return self.get_symbol_sentiment(symbol).get("score", 0.0)

    def get_sentiment_momentum(self) -> float:
        """Positive = sentiment improving, negative = deteriorating."""
        with self._lock:
            return self._market_sentiment.get("momentum", 0.0)

    def get_recent_posts(self, symbol: Optional[str] = None, limit: int = 20) -> List[Dict]:
        with self._lock:
            posts = [p for p in self._posts if not symbol or symbol in p.symbols]
            posts = sorted(posts, key=lambda p: p.published_at, reverse=True)[:limit]
        return [{
            "text":         p.text[:200],
            "source":       p.source,
            "sentiment":    p.sentiment,
            "symbols":      p.symbols,
            "score":        p.score,
            "published_at": p.published_at,
        } for p in posts]

    # ── Fetch loop ─────────────────────────────────────────────────────────────

    def _fetch_loop(self) -> None:
        while self._running:
            try:
                self._fetch_reddit()
                self._fetch_twitter()
                self._fetch_stocktwits()
                self._update_aggregated_sentiment()
                self._compute_momentum()
                self._prune_old_posts()
            except Exception as e:
                log.error(f"Social fetch error: {e}", exc_info=True)
            time.sleep(self._fetch_interval)

    # ── Reddit ─────────────────────────────────────────────────────────────────

    def _fetch_reddit(self) -> None:
        if self._reddit:
            self._fetch_reddit_praw()
        elif _REQUESTS:
            self._fetch_reddit_public()

    def _fetch_reddit_praw(self) -> None:
        for subreddit_name in REDDIT_SUBREDDITS:
            try:
                subreddit = self._reddit.subreddit(subreddit_name)
                for submission in subreddit.hot(limit=25):
                    self._process_reddit_post(
                        post_id=str(submission.id),
                        text=submission.title + " " + (submission.selftext[:500] if submission.selftext else ""),
                        author=str(submission.author),
                        score=submission.score,
                        created_utc=submission.created_utc,
                        source=f"reddit/{subreddit_name}",
                    )
            except Exception as e:
                log.debug(f"Reddit PRAW error {subreddit_name}: {e}")

    def _fetch_reddit_public(self) -> None:
        """Public Reddit JSON API — no auth required."""
        for subreddit_name in REDDIT_SUBREDDITS:
            try:
                url = f"https://www.reddit.com/r/{subreddit_name}/hot.json?limit=25"
                headers = {"User-Agent": "crypto_bot/1.0"}
                resp = requests.get(url, headers=headers, timeout=10)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                for item in data.get("data", {}).get("children", []):
                    post = item.get("data", {})
                    self._process_reddit_post(
                        post_id=post.get("id", ""),
                        text=post.get("title", "") + " " + (post.get("selftext", "")[:300]),
                        author=post.get("author", ""),
                        score=post.get("score", 0),
                        created_utc=post.get("created_utc", 0),
                        source=f"reddit/{subreddit_name}",
                    )
            except Exception as e:
                log.debug(f"Reddit public API error {subreddit_name}: {e}")

    def _process_reddit_post(self, post_id: str, text: str, author: str,
                               score: int, created_utc: float, source: str) -> None:
        if not text or post_id in self._seen_ids:
            return
        post = SocialPost()
        post.id           = post_id
        post.text         = text[:500]
        post.source       = source
        post.author       = author
        post.score        = score
        post.published_at = datetime.fromtimestamp(created_utc, tz=timezone.utc).isoformat()
        post.symbols      = self._extract_symbols(text)

        if not self._is_recent(post.published_at):
            return

        self._score_post(post)
        self._seen_ids.add(post_id)
        with self._lock:
            self._posts.append(post)

    # ── Twitter ────────────────────────────────────────────────────────────────

    def _fetch_twitter(self) -> None:
        if not self._twitter_bearer or not _REQUESTS:
            return

        headers = {"Authorization": f"Bearer {self._twitter_bearer}"}
        query = "(" + " OR ".join(f"#{q}" for q in TWITTER_QUERIES[:4]) + ") lang:en -is:retweet"
        params = {
            "query":       query,
            "max_results": 50,
            "tweet.fields": "created_at,public_metrics,author_id",
        }

        try:
            resp = requests.get(
                "https://api.twitter.com/2/tweets/search/recent",
                headers=headers, params=params, timeout=10,
            )
            if resp.status_code == 429:
                log.debug("Twitter rate limit hit")
                return
            if resp.status_code != 200:
                return

            data = resp.json()
            for tweet in data.get("data", []):
                tweet_id = tweet.get("id", "")
                if tweet_id in self._seen_ids:
                    continue
                text = tweet.get("text", "")
                if not text:
                    continue
                metrics = tweet.get("public_metrics", {})
                score   = metrics.get("like_count", 0) + metrics.get("retweet_count", 0) * 2

                post = SocialPost()
                post.id           = tweet_id
                post.text         = text[:280]
                post.source       = "twitter"
                post.score        = score
                post.published_at = tweet.get("created_at", datetime.now(timezone.utc).isoformat())
                post.symbols      = self._extract_symbols(text)

                if not self._is_recent(post.published_at):
                    continue

                self._score_post(post)
                self._seen_ids.add(tweet_id)
                with self._lock:
                    self._posts.append(post)

        except Exception as e:
            log.debug(f"Twitter fetch error: {e}")

    # ── StockTwits ────────────────────────────────────────────────────────────

    def _fetch_stocktwits(self) -> None:
        if not _REQUESTS:
            return
        symbols_to_check = ["BTC.X", "ETH.X", "SOL.X", "BNB.X", "XRP.X"]
        for sym in symbols_to_check:
            try:
                url = f"https://api.stocktwits.com/api/2/streams/symbol/{sym}.json"
                resp = requests.get(url, timeout=8)
                if resp.status_code != 200:
                    continue
                data = resp.json()
                for msg in data.get("messages", []):
                    msg_id = str(msg.get("id", ""))
                    if msg_id in self._seen_ids:
                        continue
                    text = msg.get("body", "")
                    if not text:
                        continue
                    sentiment = msg.get("entities", {}).get("sentiment", {})
                    sentiment_label = sentiment.get("basic", "") if sentiment else ""

                    post = SocialPost()
                    post.id           = msg_id
                    post.text         = text[:280]
                    post.source       = "stocktwits"
                    post.score        = msg.get("likes", {}).get("total", 0)
                    post.published_at = msg.get("created_at", datetime.now(timezone.utc).isoformat())
                    post.symbols      = self._extract_symbols(text)

                    # StockTwits provides explicit sentiment tags
                    if sentiment_label == "Bullish":
                        post.sentiment    = 0.6
                        post.is_processed = True
                    elif sentiment_label == "Bearish":
                        post.sentiment    = -0.6
                        post.is_processed = True

                    # Map stocktwits symbol to USDT pair
                    base = sym.replace(".X", "USDT")
                    if base not in post.symbols:
                        post.symbols.append(base)

                    if not self._is_recent(post.published_at):
                        continue

                    if not post.is_processed:
                        self._score_post(post)

                    self._seen_ids.add(msg_id)
                    with self._lock:
                        self._posts.append(post)

            except Exception as e:
                log.debug(f"StockTwits error {sym}: {e}")

    # ── NLP scoring ────────────────────────────────────────────────────────────

    def _score_post(self, post: SocialPost) -> None:
        if post.is_processed:
            return

        text = post.text
        vader_score   = None
        textblob_score = None

        if self._vader:
            try:
                vs = self._vader.polarity_scores(text)
                vader_score = vs["compound"]
            except Exception:
                pass

        if _TEXTBLOB:
            try:
                tb = TextBlob(text)
                textblob_score    = tb.sentiment.polarity
                post.subjectivity = float(tb.sentiment.subjectivity)
            except Exception:
                pass

        if vader_score is not None and textblob_score is not None:
            post.sentiment = 0.6 * vader_score + 0.4 * textblob_score
        elif vader_score is not None:
            post.sentiment = vader_score
        elif textblob_score is not None:
            post.sentiment = textblob_score
        else:
            post.sentiment = 0.0

        post.sentiment    = float(max(-1.0, min(1.0, post.sentiment)))
        post.is_processed = True

    # ── Aggregation ────────────────────────────────────────────────────────────

    def _update_aggregated_sentiment(self) -> None:
        import numpy as np
        now = datetime.now(timezone.utc)
        half_life = self._recency_half_life_hours * 3600

        symbol_data: Dict[str, List[Tuple[float, float, int]]] = defaultdict(list)
        market_data: List[Tuple[float, float]] = []

        with self._lock:
            posts = list(self._posts)

        for post in posts:
            if not post.is_processed:
                continue
            try:
                pub = datetime.fromisoformat(post.published_at.replace("Z", "+00:00"))
                if pub.tzinfo is None:
                    pub = pub.replace(tzinfo=timezone.utc)
                age_sec = (now - pub).total_seconds()
                time_weight = float(np.exp(-age_sec / half_life))
            except Exception:
                time_weight = 0.5

            # Score weight: high-upvote posts count more
            score_weight = min(2.0, 1.0 + np.log1p(max(0, post.score)) / 10)
            # Low subjectivity (factual) posts count more
            obj_weight = 1.0 - post.subjectivity * 0.3
            weight = time_weight * score_weight * obj_weight

            market_data.append((weight, post.sentiment))
            for sym in post.symbols:
                symbol_data[sym].append((weight, post.sentiment, post.score))

        # Market sentiment
        if market_data:
            total_w = sum(w for w, _ in market_data)
            score = sum(w * s for w, s in market_data) / total_w if total_w > 0 else 0.0
            with self._lock:
                self._market_sentiment["score"]       = round(score, 4)
                self._market_sentiment["count"]       = len(market_data)
                self._market_sentiment["last_update"] = now.isoformat()
                # Record for momentum
                self._sentiment_history.append((now, score))
                if len(self._sentiment_history) > 100:
                    self._sentiment_history.pop(0)

        # Per-symbol sentiment
        with self._lock:
            for sym, data in symbol_data.items():
                total_w = sum(w for w, _, _ in data)
                score = sum(w * s for w, s, _ in data) / total_w if total_w > 0 else 0.0
                bullish = sum(1 for _, s, _ in data if s > 0.1)
                bearish = sum(1 for _, s, _ in data if s < -0.1)
                neutral = len(data) - bullish - bearish
                avg_sc = float(np.mean([sc for _, _, sc in data]))
                self._symbol_sentiment[sym] = {
                    "score":       round(score, 4),
                    "count":       len(data),
                    "bullish":     bullish,
                    "bearish":     bearish,
                    "neutral":     neutral,
                    "avg_score":   round(avg_sc, 1),
                    "last_update": now.isoformat(),
                }

        # Save to DB
        try:
            save_sentiment(
                source="social_aggregate",
                symbol=None,
                score=self._market_sentiment.get("score", 0.0),
                details={"market": self._market_sentiment},
            )
        except Exception:
            pass

    def _compute_momentum(self) -> None:
        """
        Compute trend in sentiment: slope of last N sentiment readings.
        Positive momentum = sentiment improving over time.
        """
        import numpy as np
        with self._lock:
            history = list(self._sentiment_history)

        if len(history) < 5:
            return

        recent = history[-min(20, len(history)):]
        times  = np.array([(t - recent[0][0]).total_seconds() / 3600 for t, _ in recent])
        scores = np.array([s for _, s in recent])

        if times[-1] > 0:
            try:
                slope = float(np.polyfit(times, scores, 1)[0])
                with self._lock:
                    self._market_sentiment["momentum"] = round(slope, 6)
            except Exception:
                pass

    def _prune_old_posts(self) -> None:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self._max_post_age_hours * 2)
        with self._lock:
            before = len(self._posts)
            self._posts = [p for p in self._posts if self._is_recent(p.published_at, cutoff)]
        log.debug(f"Post prune: {before} → {len(self._posts)}")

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

    def _is_recent(self, date_str: str, cutoff: Optional[datetime] = None) -> bool:
        if cutoff is None:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=self._max_post_age_hours)
        try:
            pub = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            if pub.tzinfo is None:
                pub = pub.replace(tzinfo=timezone.utc)
            return pub >= cutoff
        except Exception:
            return True


# Module-level instance
_social_instance: Optional[SocialAnalyzer] = None
_social_lock = threading.Lock()


def get_social_analyzer() -> SocialAnalyzer:
    global _social_instance
    with _social_lock:
        if _social_instance is None:
            _social_instance = SocialAnalyzer()
    return _social_instance
