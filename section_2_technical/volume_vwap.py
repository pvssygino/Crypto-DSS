# section_2_technical/volume_vwap.py
from __future__ import annotations

from collections import defaultdict
import math
import pandas as pd

from data_engine.bybit_client import compute_atr
from schemas.state import VolumeProfileState


def compute_daily_vwap(klines_15m: pd.DataFrame) -> tuple[float, float, float]:
    """Restituisce (vwap_daily, vwap_std, vwap_zscore)."""
    df = klines_15m.copy()
    current_price = float(df["close"].iloc[-1])

    last_day_utc = df["timestamp"].iloc[-1].normalize()
    session_df = df[df["timestamp"] >= last_day_utc]
    # Se siamo nelle prime ore dopo la mezzanotte UTC, usa finestra mobile 24h (96 barre da 15m)
    if len(session_df) < 8:
        session_df = df.tail(96)

    tp = (session_df["high"] + session_df["low"] + session_df["close"]) / 3.0
    vol = session_df["volume"]
    vol_sum = float(vol.sum())

    if vol_sum <= 1e-12:
        return round(current_price, 4), 0.0, 0.0

    vwap = float((tp * vol).sum() / vol_sum)
    var = float((vol * ((tp - vwap) ** 2)).sum() / vol_sum)
    std = math.sqrt(max(var, 0.0))
    zscore = (current_price - vwap) / std if std > 1e-12 else 0.0

    return round(vwap, 4), round(std, 4), round(zscore, 3)


def compute_volume_profile(
    klines_1h: pd.DataFrame,
    lookback_bars: int = 120,
    value_area_pct: float = 0.70,
) -> tuple[VolumeProfileState, float, dict[int, float]]:
    """
    Costruisce il Volume Profile sulle ultime ~120 ore (5 giorni).
    Restituisce (VolumeProfileState, bin_size, mappa_densita_normalizzata).
    """
    closed = klines_1h.iloc[:-1].tail(lookback_bars).reset_index(drop=True)
    atr_1h = float(compute_atr(closed, period=14).iloc[-1])
    bin_size = max(0.25 * atr_1h, 1e-6)

    bin_vol: dict[int, float] = defaultdict(float)
    for row in closed.itertuples(index=False):
        b_low = int(row.low // bin_size)
        b_high = int(row.high // bin_size)
        span = max(b_high - b_low + 1, 1)
        vol_per_bin = float(row.volume) / span
        for b in range(b_low, b_high + 1):
            bin_vol[b] += vol_per_bin

    if not bin_vol:
        p = float(closed["close"].iloc[-1])
        return VolumeProfileState(poc=round(p, 4), vah=round(p, 4), val=round(p, 4)), bin_size, {}

    sorted_bins = sorted(bin_vol.keys())
    poc_bin = max(bin_vol, key=bin_vol.get)
    max_vol = bin_vol[poc_bin]
    total_vol = sum(bin_vol.values())

    # Espansione Value Area (70% dei volumi attorno al POC)
    poc_idx = sorted_bins.index(poc_bin)
    low_idx = poc_idx
    high_idx = poc_idx
    acc_vol = bin_vol[poc_bin]
    target_vol = total_vol * value_area_pct

    while acc_vol < target_vol and (low_idx > 0 or high_idx < len(sorted_bins) - 1):
        vol_below = bin_vol[sorted_bins[low_idx - 1]] if low_idx > 0 else -1.0
        vol_above = bin_vol[sorted_bins[high_idx + 1]] if high_idx < len(sorted_bins) - 1 else -1.0

        if vol_above >= vol_below and high_idx < len(sorted_bins) - 1:
            high_idx += 1
            acc_vol += bin_vol[sorted_bins[high_idx]]
        elif low_idx > 0:
            low_idx -= 1
            acc_vol += bin_vol[sorted_bins[low_idx]]
        else:
            break

    poc = (poc_bin + 0.5) * bin_size
    vah = (sorted_bins[high_idx] + 1.0) * bin_size
    val = sorted_bins[low_idx] * bin_size

    density_map = {b: (v / max_vol if max_vol > 0 else 0.0) for b, v in bin_vol.items()}
    vp_state = VolumeProfileState(poc=round(poc, 4), vah=round(vah, 4), val=round(val, 4))
    return vp_state, bin_size, density_map