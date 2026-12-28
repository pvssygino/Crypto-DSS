# section_1_context/news_feed.py
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import re
import xml.etree.ElementTree as ET
import httpx

from schemas.state import NewsEvent, NewsRiskState

RSS_FEEDS = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph": "https://cointelegraph.com/rss",
}

HIGH_RISK_RE = re.compile(
    r"\b("
    r"hacked|exploit(?:ed|s)?|depeg(?:ged|s)?|insolven\w+|bankrupt\w*|"
    r"sec sues|fomc|cpi|fed rate|emergency|withdrawals?\s+halted|"
    r"liquidation cascade|security breach|drained|rug\s*pull"
    r")\b",
    re.IGNORECASE,
)

CATALYST_RE = re.compile(
    r"\b(etf|approved|blackrock|upgrade|mainnet|partnership|rate cut)\b",
    re.IGNORECASE,
)

STOP_WORDS = {
    "with", "that", "this", "from", "more", "than", "says", "over", "after",
    "amid", "into", "news", "crypto", "million", "billion", "confirms", "report",
    "users", "user", "funds", "safe", "time", "update", "major", "ahead",
}


def _classify_headline(title: str) -> tuple[float, int]:
    if HIGH_RISK_RE.search(title):
        return 0.85, -1
    if CATALYST_RE.search(title):
        return 0.35, 1
    return 0.0, 0


def _headline_stems(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {w[:5] for w in words if len(w) >= 4 and w not in STOP_WORDS}


def _is_duplicate(ev_a: NewsEvent, ev_b: NewsEvent) -> bool:
    if ev_a.polarity != ev_b.polarity:
        return False
    stems_a = _headline_stems(ev_a.title)
    stems_b = _headline_stems(ev_b.title)
    if not stems_a or not stems_b:
        return False
    overlap = stems_a & stems_b
    jaccard = len(overlap) / len(stems_a | stems_b)
    return len(overlap) >= 2 or jaccard >= 0.30


def analyze_news_risk(
    veto_threshold: float = 0.75,
    half_life_hours: float = 4.0,
    timeout: float = 6.0,
) -> NewsRiskState:
    now = datetime.now(timezone.utc)
    lam = math.log(2.0) / half_life_hours
    raw_events: list[NewsEvent] = []

    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for source, url in RSS_FEEDS.items():
            try:
                resp = client.get(url)
                resp.raise_for_status()
                root = ET.fromstring(resp.text)
            except Exception:
                continue

            for item in root.findall(".//item")[:15]:
                title = (item.findtext("title") or "").strip()
                pub_raw = (item.findtext("pubDate") or "").strip()
                if not title or not pub_raw:
                    continue

                try:
                    pub_dt = parsedate_to_datetime(pub_raw).astimezone(timezone.utc)
                except Exception:
                    continue

                age_hours = max((now - pub_dt).total_seconds() / 3600.0, 0.0)
                if age_hours > 24.0:
                    continue

                impact, polarity = _classify_headline(title)
                if impact == 0.0:
                    continue

                decayed = impact * math.exp(-lam * age_hours)
                if decayed >= 0.05:
                    raw_events.append(
                        NewsEvent(
                            title=title,
                            source=source,
                            published_utc=pub_dt.isoformat(),
                            impact=impact,
                            polarity=polarity,
                            decayed_weight=round(decayed, 3),
                        )
                    )

    # Deduplicazione: ordina per peso decrescente e tieni una sola voce per notizia
    raw_events.sort(key=lambda e: e.decayed_weight, reverse=True)
    deduped: list[NewsEvent] = []
    for ev in raw_events:
        if not any(_is_duplicate(ev, kept) for kept in deduped):
            deduped.append(ev)

    # Solo gli eventi negativi contribuiscono allo score di rischio/veto
    risk_score = sum(e.decayed_weight for e in deduped if e.polarity == -1)

    return NewsRiskState(
        score=round(risk_score, 3),
        veto=risk_score >= veto_threshold,
        active_events=deduped[:5],
    )