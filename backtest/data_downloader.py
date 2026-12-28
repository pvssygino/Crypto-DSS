# backtest/data_downloader.py
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
import httpx
import numpy as np
import pandas as pd

CACHE_DIR = Path("data") / "cache"
WARMUP_DAYS = 42  # >= 250 candele 4H per stabilizzare la EMA 200 fin dal giorno 1


@dataclass
class SymbolHistoricalData:
    symbol: str
    klines_15m: pd.DataFrame
    klines_1h: pd.DataFrame
    klines_4h: pd.DataFrame
    oi_1h: pd.DataFrame
    funding_hist: pd.DataFrame
    btc_15m: pd.DataFrame
    btc_4h: pd.DataFrame


def to_epoch_ms(series: pd.Series) -> np.ndarray:
    """Converte una Series di timestamp UTC in millisecondi epoch."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((series - epoch) // pd.Timedelta("1ms")).to_numpy(dtype=np.int64)


class BybitHistoricalDownloader:
    BASE_URL = "https://api.bybit.com"

    def __init__(self, timeout: float = 15.0, sleep_sec: float = 0.25) -> None:
        self._client = httpx.Client(base_url=self.BASE_URL, timeout=timeout)
        self._sleep = sleep_sec

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> BybitHistoricalDownloader:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _get(self, path: str, params: dict, max_retries: int = 6) -> dict:
        for attempt in range(max_retries):
            if self._sleep > 0:
                time.sleep(self._sleep)

            try:
                resp = self._client.get(path, params=params)
            except httpx.HTTPError as exc:
                if attempt < max_retries - 1:
                    wait = min(3.0 * (2 ** attempt), 30.0)
                    print(f"   [Rete] {exc} -> riprovo tra {wait:.0f}s...")
                    time.sleep(wait)
                    continue
                raise

            if resp.status_code == 429:
                wait = min(3.0 * (2 ** attempt), 30.0)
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
                wait = min(3.0 * (2 ** attempt), 30.0)
                print(f"   [Bybit 10006] Rate limit raggiunto, pausa {wait:.0f}s prima di riprovare...")
                time.sleep(wait)
                continue

            raise RuntimeError(f"Bybit API error {ret_code}: {payload.get('retMsg')}")

        raise RuntimeError("Bybit API: superato il numero massimo di tentativi per rate limit.")

    def fetch_klines_range(
        self, symbol: str, interval: str, start_ms: int, end_ms: int
    ) -> pd.DataFrame:
        all_rows: list[list[str]] = []
        cur_end = end_ms
        prev_earliest = end_ms + 1

        for _ in range(45):
            res = self._get(
                "/v5/market/kline",
                {
                    "category": "linear",
                    "symbol": symbol,
                    "interval": interval,
                    "limit": 1000,
                    "end": cur_end,
                },
            )
            rows = res.get("list", [])
            if not rows:
                break

            all_rows.extend(rows)
            earliest = min(int(r[0]) for r in rows)
            if earliest <= start_ms or earliest >= prev_earliest:
                break

            prev_earliest = earliest
            cur_end = earliest - 1

        if not all_rows:
            raise ValueError(f"Nessuna candela storica scaricata per {symbol} ({interval})")

        df = pd.DataFrame(
            all_rows,
            columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms", utc=True)
        for col in ["open", "high", "low", "close", "volume", "turnover"]:
            df[col] = df[col].astype(float)

        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        start_dt = pd.to_datetime(start_ms, unit="ms", utc=True)
        end_dt = pd.to_datetime(end_ms, unit="ms", utc=True)
        return df[(df["timestamp"] >= start_dt) & (df["timestamp"] <= end_dt)].reset_index(drop=True)

    def fetch_oi_range(
        self, symbol: str, start_ms: int, end_ms: int, interval_time: str = "1h"
    ) -> pd.DataFrame:
        all_rows: list[dict] = []
        cursor = ""

        for _ in range(35):
            params: dict = {
                "category": "linear",
                "symbol": symbol,
                "intervalTime": interval_time,
                "startTime": start_ms,
                "endTime": end_ms,
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor

            res = self._get("/v5/market/open-interest", params)
            rows = res.get("list", [])
            if not rows:
                break

            all_rows.extend(rows)
            earliest = min(int(r["timestamp"]) for r in rows)
            next_cursor = res.get("nextPageCursor") or ""
            if not next_cursor or earliest <= start_ms:
                break

            cursor = next_cursor

        if not all_rows:
            raise ValueError(f"Nessun dato OI storico scaricato per {symbol}")

        df = pd.DataFrame(all_rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms", utc=True)
        df["open_interest"] = df["openInterest"].astype(float)
        df = (
            df[["timestamp", "open_interest"]]
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        return df

    def fetch_funding_range(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        all_rows: list[dict] = []
        cur_end = end_ms
        prev_earliest = end_ms + 1

        for _ in range(18):
            res = self._get(
                "/v5/market/funding/history",
                {
                    "category": "linear",
                    "symbol": symbol,
                    "limit": 200,
                    "endTime": cur_end,
                },
            )
            rows = res.get("list", [])
            if not rows:
                break

            all_rows.extend(rows)
            earliest = min(int(r["fundingRateTimestamp"]) for r in rows)
            if earliest <= start_ms or earliest >= prev_earliest:
                break

            prev_earliest = earliest
            cur_end = earliest - 1

        if not all_rows:
            raise ValueError(f"Nessun dato Funding storico scaricato per {symbol}")

        df = pd.DataFrame(all_rows)
        df["timestamp"] = pd.to_datetime(
            df["fundingRateTimestamp"].astype(np.int64), unit="ms", utc=True
        )
        df["funding_rate"] = df["fundingRate"].astype(float)
        df = (
            df[["timestamp", "funding_rate"]]
            .drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        start_dt = pd.to_datetime(start_ms, unit="ms", utc=True)
        return df[df["timestamp"] >= start_dt].reset_index(drop=True)


def _load_or_fetch_csv(
    cache_path: Path,
    min_start_dt: pd.Timestamp,
    fetcher,
    refresh: bool = False,
) -> pd.DataFrame:
    if cache_path.exists() and not refresh:
        df = pd.read_csv(cache_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if not df.empty:
            age_hours = (pd.Timestamp.now(tz="UTC") - df["timestamp"].iloc[-1]).total_seconds() / 3600.0
            covers_start = df["timestamp"].iloc[0] <= min_start_dt + pd.Timedelta(hours=12)
            if covers_start and age_hours <= 12.0:
                return df

    df = fetcher()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def load_symbol_history(
    symbol: str,
    days: int = 45,
    refresh: bool = False,
) -> SymbolHistoricalData:
    symbol = symbol.upper()
    now_dt = datetime.now(timezone.utc)
    total_days = days + WARMUP_DAYS
    start_dt = pd.Timestamp(now_dt - timedelta(days=total_days))
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(now_dt.timestamp() * 1000)

    with BybitHistoricalDownloader() as dl:
        k15 = _load_or_fetch_csv(
            CACHE_DIR / f"{symbol}_15m_{total_days}d.csv",
            start_dt,
            lambda: dl.fetch_klines_range(symbol, "15", start_ms, end_ms),
            refresh=refresh,
        )
        k1h = _load_or_fetch_csv(
            CACHE_DIR / f"{symbol}_1h_{total_days}d.csv",
            start_dt,
            lambda: dl.fetch_klines_range(symbol, "60", start_ms, end_ms),
            refresh=refresh,
        )
        k4h = _load_or_fetch_csv(
            CACHE_DIR / f"{symbol}_4h_{total_days}d.csv",
            start_dt,
            lambda: dl.fetch_klines_range(symbol, "240", start_ms, end_ms),
            refresh=refresh,
        )
        oi1h = _load_or_fetch_csv(
            CACHE_DIR / f"{symbol}_oi1h_{total_days}d.csv",
            start_dt,
            lambda: dl.fetch_oi_range(symbol, start_ms, end_ms, "1h"),
            refresh=refresh,
        )
        fr = _load_or_fetch_csv(
            CACHE_DIR / f"{symbol}_funding_{total_days}d.csv",
            start_dt,
            lambda: dl.fetch_funding_range(symbol, start_ms, end_ms),
            refresh=refresh,
        )
        if symbol == "BTCUSDT":
            btc15 = k15
            btc4h = k4h
        else:
            btc15 = _load_or_fetch_csv(
                CACHE_DIR / f"BTCUSDT_15m_{total_days}d.csv",
                start_dt,
                lambda: dl.fetch_klines_range("BTCUSDT", "15", start_ms, end_ms),
                refresh=refresh,
            )
            btc4h = _load_or_fetch_csv(
                CACHE_DIR / f"BTCUSDT_4h_{total_days}d.csv",
                start_dt,
                lambda: dl.fetch_klines_range("BTCUSDT", "240", start_ms, end_ms),
                refresh=refresh,
            )

    return SymbolHistoricalData(
        symbol=symbol,
        klines_15m=k15,
        klines_1h=k1h,
        klines_4h=k4h,
        oi_1h=oi1h,
        funding_hist=fr,
        btc_15m=btc15,
        btc_4h=btc4h,
    )