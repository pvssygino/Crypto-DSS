# section_1_context/derivatives.py
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from data_engine.bybit_client import compute_atr
from schemas.state import DerivativesFlowState, OrderBookWall

OrderBookSnapshot = dict[str, list[tuple[float, float]]]


def _compute_snapshot_obi(snap: OrderBookSnapshot) -> float:
    bids = snap["bids"]
    asks = snap["asks"]
    if not bids or not asks:
        return 0.0
    mid_price = 0.5 * (bids[0][0] + asks[0][0])
    bid_vol = sum(size for price, size in bids if price >= mid_price * 0.99)
    ask_vol = sum(size for price, size in asks if price <= mid_price * 1.01)
    denom = bid_vol + ask_vol
    return (bid_vol - ask_vol) / denom if denom > 0 else 0.0


def analyze_derivatives_flow(
    klines_15m: pd.DataFrame,
    klines_1h: pd.DataFrame,
    orderbook: OrderBookSnapshot | list[OrderBookSnapshot],
    oi_1h: pd.DataFrame,
    funding_hist: pd.DataFrame,
    absorption_window: int = 8,
) -> DerivativesFlowState:
    snapshots = [orderbook] if isinstance(orderbook, dict) else orderbook
    latest = snapshots[-1]
    bids = latest["bids"]
    asks = latest["asks"]
    mid_price = 0.5 * (bids[0][0] + asks[0][0])

    # 1. Order Book Imbalance entro +/- 1%: mediana sugli snapshot (anti-flickering)
    obi_values = [_compute_snapshot_obi(s) for s in snapshots]
    obi_1pct = float(np.median(obi_values)) if obi_values else 0.0

    # 2. Muri persistenti (> 3 sigma) entro +/- 5%: prende la size minima vista in tutti gli snapshot
    walls: list[OrderBookWall] = []
    for side_label, side_key, in_band in [
        ("BID", "bids", lambda p: p >= mid_price * 0.95),
        ("ASK", "asks", lambda p: p <= mid_price * 1.05),
    ]:
        latest_levels = [(p, s) for p, s in latest[side_key] if in_band(p)]
        if len(latest_levels) < 10:
            continue

        snap_maps = [{p: s for p, s in snap[side_key]} for snap in snapshots]
        # Baseline media/deviazione sullo stato attuale del book
        latest_usd = np.array([p * s for p, s in latest_levels], dtype=float)
        mu, sigma = float(latest_usd.mean()), float(latest_usd.std())
        if sigma <= 0:
            continue

        for price, _ in latest_levels:
            persistent_size = min(m.get(price, 0.0) for m in snap_maps)
            if persistent_size <= 0:
                continue
            persistent_usd = price * persistent_size
            z = (persistent_usd - mu) / sigma
            if z >= 3.0:
                walls.append(
                    OrderBookWall(
                        side=side_label,
                        price=round(price, 4),
                        size_usd=round(persistent_usd, 2),
                        zscore=round(z, 2),
                    )
                )

    walls.sort(key=lambda w: w.zscore, reverse=True)
    walls = walls[:6]

    # 3. Indice di Assorbimento CVD (scalato con sqrt(N) sull'ATR)
    closed_15m = klines_15m.iloc[:-1].copy()
    atr_15m = float(compute_atr(closed_15m, period=14).iloc[-1])
    recent = closed_15m.tail(absorption_window)

    bar_range = (recent["high"] - recent["low"]).replace(0.0, np.nan)
    delta_proxy = (
        recent["volume"] * ((2.0 * recent["close"] - recent["high"] - recent["low"]) / bar_range)
    ).fillna(0.0)

    d_cvd = float(delta_proxy.sum())
    v_tot = float(recent["volume"].sum())
    d_price = float(recent["close"].iloc[-1] - recent["open"].iloc[0])

    effort = abs(d_cvd / v_tot) if v_tot > 0 else 0.0
    expected_move = atr_15m * math.sqrt(max(len(recent), 1))
    result_norm = abs(d_price / expected_move) if expected_move > 1e-12 else 0.0
    excess_effort = max(effort - result_norm, 0.0)
    cvd_absorption = float(-np.sign(d_cvd) * excess_effort)
    if abs(cvd_absorption) < 1e-6:
        cvd_absorption = 0.0

    # 4. Matrice Prezzo vs Open Interest (ultime 2 barre 1H chiuse)
    oi_delta_pct = 0.0
    if len(oi_1h) >= 2:
        oi_prev = float(oi_1h["open_interest"].iloc[-2])
        oi_curr = float(oi_1h["open_interest"].iloc[-1])
        if oi_prev > 0:
            oi_delta_pct = (oi_curr - oi_prev) / oi_prev * 100.0

    closed_1h = klines_1h.iloc[:-1]
    price_delta_1h_pct = (
        (float(closed_1h["close"].iloc[-1]) - float(closed_1h["close"].iloc[-2]))
        / float(closed_1h["close"].iloc[-2])
        * 100.0
    )

    if abs(oi_delta_pct) < 0.15 or abs(price_delta_1h_pct) < 0.10:
        oi_quadrant = "NEUTRAL"
    elif price_delta_1h_pct > 0 and oi_delta_pct > 0:
        oi_quadrant = "NEW_LONGS"
    elif price_delta_1h_pct > 0 and oi_delta_pct < 0:
        oi_quadrant = "SHORT_COVERING"
    elif price_delta_1h_pct < 0 and oi_delta_pct > 0:
        oi_quadrant = "NEW_SHORTS"
    else:
        oi_quadrant = "LONG_LIQUIDATION"

    # 5. Funding Rate Z-Score (30 giorni ~ 90 osservazioni a 8h)
    fr_series = funding_hist["funding_rate"].tail(90)
    fr_current = float(fr_series.iloc[-1])
    fr_mean = float(fr_series.mean())
    fr_std = float(fr_series.std(ddof=1))
    fr_zscore = (fr_current - fr_mean) / fr_std if fr_std > 1e-12 else 0.0

    return DerivativesFlowState(
        obi_1pct=round(obi_1pct, 3),
        cvd_absorption_15m=round(cvd_absorption, 3),
        oi_delta_1h_pct=round(oi_delta_pct, 3),
        oi_price_quadrant=oi_quadrant,
        funding_rate_current=round(fr_current, 6),
        funding_zscore_30d=round(fr_zscore, 2),
        ob_walls=walls,
    )