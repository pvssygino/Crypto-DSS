# section_1_context/liquidation_map.py
from __future__ import annotations

from collections import defaultdict
import pandas as pd

from data_engine.bybit_client import compute_atr
from schemas.state import EstimatedLiquidationsState, LiquidationCluster


def estimate_liquidation_map(
    klines_1h: pd.DataFrame,
    oi_1h: pd.DataFrame,
    leverages: tuple[int, ...] = (10, 25, 50),
    maint_margin: float = 0.005,
    top_n: int = 3,
) -> EstimatedLiquidationsState:
    df = klines_1h.copy()
    atr_1h = float(compute_atr(df, period=14).iloc[-1])
    bin_size = max(0.25 * atr_1h, 1e-6)
    current_price = float(df["close"].iloc[-1])

    # Allineamento su timestamp orario
    df["hour_ts"] = df["timestamp"].dt.floor("h")
    oi_aligned = oi_1h.copy()
    oi_aligned["hour_ts"] = oi_aligned["timestamp"].dt.floor("h")
    oi_aligned["oi_delta"] = oi_aligned["open_interest"].diff()

    merged = pd.merge(
        df[["hour_ts", "high", "low", "close"]],
        oi_aligned[["hour_ts", "oi_delta"]],
        on="hour_ts",
        how="inner",
    ).dropna(subset=["oi_delta"])

    long_bins: dict[int, float] = defaultdict(float)   # Liquidazioni Long (sotto il prezzo)
    short_bins: dict[int, float] = defaultdict(float)  # Liquidazioni Short (sopra il prezzo)

    for row in merged.itertuples(index=False):
        low_bin = int(row.low // bin_size)
        high_bin = int(row.high // bin_size)

        # Pulizia: i livelli attraversati dalla candela corrente sono già stati liquidati
        for b in list(long_bins.keys()):
            if b >= low_bin:
                del long_bins[b]
        for b in list(short_bins.keys()):
            if b <= high_bin:
                del short_bins[b]

        # Se sono entrate nuove posizioni a leva (oi_delta > 0), proietta le liquidazioni
        if row.oi_delta > 0:
            p = row.close
            weight = row.oi_delta / len(leverages)
            for lev in leverages:
                p_liq_long = p * (1.0 - (1.0 / lev) + maint_margin)
                p_liq_short = p * (1.0 + (1.0 / lev) - maint_margin)
                long_bins[int(p_liq_long // bin_size)] += weight
                short_bins[int(p_liq_short // bin_size)] += weight

    # Filtro entro +/- 15% dal prezzo attuale e normalizzazione [0, 1]
    above_raw = [
        ((b + 0.5) * bin_size, val)
        for b, val in short_bins.items()
        if current_price < (b + 0.5) * bin_size <= current_price * 1.15
    ]
    below_raw = [
        ((b + 0.5) * bin_size, val)
        for b, val in long_bins.items()
        if current_price * 0.85 <= (b + 0.5) * bin_size < current_price
    ]

    all_vals = [v for _, v in above_raw] + [v for _, v in below_raw]
    max_val = max(all_vals) if all_vals else 1.0

    above_sorted = sorted(above_raw, key=lambda x: x[1], reverse=True)[:top_n]
    below_sorted = sorted(below_raw, key=lambda x: x[1], reverse=True)[:top_n]

    return EstimatedLiquidationsState(
        above_clusters=[
            LiquidationCluster(price=round(p, 4), intensity=round(v / max_val, 3))
            for p, v in sorted(above_sorted, key=lambda x: x[0])
        ],
        below_clusters=[
            LiquidationCluster(price=round(p, 4), intensity=round(v / max_val, 3))
            for p, v in sorted(below_sorted, key=lambda x: x[0], reverse=True)
        ],
    )