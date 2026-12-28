# section_1_context/regime.py
from __future__ import annotations

import pandas as pd

from data_engine.bybit_client import compute_atr
from schemas.state import RegimeState


def analyze_regime(klines_1h: pd.DataFrame, er_window: int = 20) -> RegimeState:
    closed = klines_1h.iloc[:-1].reset_index(drop=True)
    closes = closed["close"]

    # Kaufman Efficiency Ratio (ER) su finestra 20 candele 1H
    net_move = abs(float(closes.iloc[-1] - closes.iloc[-1 - er_window]))
    volatility_sum = float(closes.diff().abs().tail(er_window).sum())
    er = net_move / volatility_sum if volatility_sum > 1e-12 else 0.0
    direction = 1 if float(closes.iloc[-1] - closes.iloc[-1 - er_window]) >= 0 else -1

    # Volatility Ratio: ATR(14) / ATR(100)
    atr_14 = float(compute_atr(closed, period=14).iloc[-1])
    atr_100 = float(compute_atr(closed, period=100).iloc[-1])
    vr = atr_14 / atr_100 if atr_100 > 1e-12 else 1.0

    if vr > 1.5:
        state = "HIGH_VOL_CHAOS"
    elif er >= 0.35:
        state = "TRENDING_UP" if direction > 0 else "TRENDING_DOWN"
    else:
        state = "RANGING"

    return RegimeState(
        efficiency_ratio_1h=round(er, 3),
        volatility_ratio=round(vr, 3),
        state=state,
    )


def check_btc_veto(btc_klines_15m: pd.DataFrame, threshold_pct: float = 1.5) -> tuple[bool, float]:
    """Attiva il veto se BTC si muove di oltre +/-1.5% nell'ultima candela 15m."""
    last_bar = btc_klines_15m.iloc[-1]
    prev_close = float(btc_klines_15m["close"].iloc[-2])
    curr_price = float(last_bar["close"])
    change_pct = (curr_price - prev_close) / prev_close * 100.0
    range_pct = (float(last_bar["high"]) - float(last_bar["low"])) / prev_close * 100.0

    veto = (abs(change_pct) >= threshold_pct) or (range_pct >= threshold_pct * 1.4)
    return veto, round(change_pct, 3)