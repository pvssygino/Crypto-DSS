# data_engine/bybit_client.py
from __future__ import annotations

import threading
import time
import httpx
import numpy as np
import pandas as pd

_RATE_LOCK = threading.Lock()
_LAST_REQ_TS = 0.0
_MIN_REQ_INTERVAL_SEC = 0.35  # max ~2.8 req/sec complessive (evita Bybit 10006)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calcola l'Average True Range (Wilder smoothing) senza NaN iniziali."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


class BybitPublicClient:
    BASE_URL = "https://api.bybit.com"

    def __init__(self, timeout: float = 12.0) -> None:
        self._client = httpx.Client(base_url=self.BASE_URL, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> BybitPublicClient:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _get(self, path: str, params: dict | None = None, max_retries: int = 5) -> dict:
        global _LAST_REQ_TS

        for attempt in range(max_retries):
            # Throttling globale thread-safe: evita picchi simultanei dai worker
            with _RATE_LOCK:
                now = time.monotonic()
                wait_slot = _MIN_REQ_INTERVAL_SEC - (now - _LAST_REQ_TS)
                if wait_slot > 0:
                    time.sleep(wait_slot)
                _LAST_REQ_TS = time.monotonic()

            try:
                resp = self._client.get(path, params=params)
            except httpx.HTTPError as exc:
                if attempt < max_retries - 1:
                    wait = min(2.0 * (2 ** attempt), 20.0)
                    print(f"   [Rete Bybit] {exc} -> riprovo tra {wait:.0f}s...")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Errore rete Bybit: {exc}") from exc

            if resp.status_code == 429 and attempt < max_retries - 1:
                wait = min(3.0 * (2 ** attempt), 25.0)
                print(f"   [Bybit HTTP 429] Rate limit, pausa {wait:.0f}s...")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            payload = resp.json()
            ret_code = payload.get("retCode")

            if ret_code == 0:
                return payload["result"]

            # 10006 = Too many visits (API Rate Limit Bybit)
            if ret_code == 10006 and attempt < max_retries - 1:
                wait = min(3.0 * (2 ** attempt), 25.0)
                print(f"   [Bybit 10006] Rate limit live, pausa {wait:.0f}s prima di riprovare...")
                time.sleep(wait)
                continue

            raise RuntimeError(f"Bybit API error {ret_code}: {payload.get('retMsg')}")

        raise RuntimeError("Bybit API: superato il numero massimo di tentativi per rate limit.")

    def get_klines(
        self,
        symbol: str,
        interval: str = "15",
        limit: int = 200,
    ) -> pd.DataFrame:
        res = self._get(
            "/v5/market/kline",
            {
                "category": "linear",
                "symbol": symbol.upper(),
                "interval": str(interval),
                "limit": int(limit),
            },
        )
        rows = res.get("list", [])
        if not rows:
            raise ValueError(f"Nessuna candela ricevuta da Bybit per {symbol} ({interval})")

        df = pd.DataFrame(
            rows,
            columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms", utc=True)
        for col in ["open", "high", "low", "close", "volume", "turnover"]:
            df[col] = df[col].astype(float)

        return (
            df.drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    def get_orderbook(
        self,
        symbol: str,
        limit: int = 200,
    ) -> dict[str, list[tuple[float, float]]]:
        res = self._get(
            "/v5/market/orderbook",
            {
                "category": "linear",
                "symbol": symbol.upper(),
                "limit": int(limit),
            },
        )
        bids = [(float(p), float(s)) for p, s in res.get("b", [])]
        asks = [(float(p), float(s)) for p, s in res.get("a", [])]
        return {"bids": bids, "asks": asks}

    def get_orderbook_snapshots(
        self,
        symbol: str,
        limit: int = 200,
        samples: int = 3,
        interval_sec: float = 0.6,
    ) -> list[dict[str, list[tuple[float, float]]]]:
        """Raccoglie piu snapshot ravvicinati del book L2 per filtrare spoofing."""
        n_samples = max(int(samples), 1)
        snaps: list[dict[str, list[tuple[float, float]]]] = []
        for idx in range(n_samples):
            snaps.append(self.get_orderbook(symbol, limit=limit))
            if idx < n_samples - 1 and interval_sec > 0:
                time.sleep(interval_sec)
        return snaps

    def get_open_interest(
        self,
        symbol: str,
        interval_time: str = "1h",
        limit: int = 200,
    ) -> pd.DataFrame:
        res = self._get(
            "/v5/market/open-interest",
            {
                "category": "linear",
                "symbol": symbol.upper(),
                "intervalTime": interval_time,
                "limit": int(limit),
            },
        )
        rows = res.get("list", [])
        if not rows:
            raise ValueError(f"Nessun dato Open Interest ricevuto per {symbol}")

        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms", utc=True)
        df["open_interest"] = df["openInterest"].astype(float)
        return (
            df[["timestamp", "open_interest"]]
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    def get_funding_history(
        self,
        symbol: str,
        limit: int = 100,
    ) -> pd.DataFrame:
        res = self._get(
            "/v5/market/funding/history",
            {
                "category": "linear",
                "symbol": symbol.upper(),
                "limit": int(limit),
            },
        )
        rows = res.get("list", [])
        if not rows:
            raise ValueError(f"Nessun dato Funding Rate ricevuto per {symbol}")

        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(
            df["fundingRateTimestamp"].astype(np.int64), unit="ms", utc=True
        )
        df["funding_rate"] = df["fundingRate"].astype(float)
        return (
            df[["timestamp", "funding_rate"]]
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
