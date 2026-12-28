# section_2_technical/mtf_structure.py
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class SwingPoint:
    price: float
    kind: str       # "HIGH" o "LOW"
    timeframe: str  # "4H", "1H", "15M"
    tf_weight: float


def find_swings(
    df: pd.DataFrame,
    timeframe: str,
    tf_weight: float,
    left: int = 3,
    right: int = 3,
    lookback: int = 160,
    max_per_side: int = 8,
) -> list[SwingPoint]:
    """Individua massimi e minimi swing confermati sulle candele chiuse."""
    closed = df.iloc[:-1].tail(lookback).reset_index(drop=True)
    n = len(closed)
    if n < left + right + 1:
        return []

    highs = closed["high"].to_numpy(dtype=float)
    lows = closed["low"].to_numpy(dtype=float)

    swing_highs: list[SwingPoint] = []
    swing_lows: list[SwingPoint] = []

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]

        if highs[i] == win_h.max() and highs[i] > win_h.min():
            swing_highs.append(SwingPoint(float(highs[i]), "HIGH", timeframe, tf_weight))
        if lows[i] == win_l.min() and lows[i] < win_l.max():
            swing_lows.append(SwingPoint(float(lows[i]), "LOW", timeframe, tf_weight))

    return swing_highs[-max_per_side:] + swing_lows[-max_per_side:]


def _compute_tf_bias(df: pd.DataFrame, ema_period: int = 50, slope_bars: int = 5) -> int:
    """+1 rialzista (prezzo > EMA50 e pendenza > 0), -1 ribassista, 0 neutro/misto."""
    closed = df.iloc[:-1]
    if len(closed) < ema_period + slope_bars:
        return 0

    closes = closed["close"]
    ema = closes.ewm(span=ema_period, adjust=False).mean()
    last_close = float(closes.iloc[-1])
    last_ema = float(ema.iloc[-1])
    prev_ema = float(ema.iloc[-1 - slope_bars])
    slope = last_ema - prev_ema

    if last_close > last_ema and slope > 0:
        return 1
    if last_close < last_ema and slope < 0:
        return -1
    return 0


def compute_macro_bias_4h(
    klines_4h: pd.DataFrame,
    ema_period: int = 200,
    slope_bars: int = 6,
    deadband_pct: float = 0.002,
) -> int:
    """
    Filtro Macro Regime su 4H EMA 200 (~33 giorni di struttura).
    +1: prezzo > EMA200 (+0.2%) e pendenza >= 0 (macro bull)
    -1: prezzo < EMA200 (-0.2%) e pendenza <= 0 (macro bear)
     0: fase di transizione / incrocio
    """
    closed = klines_4h.iloc[:-1]
    if len(closed) < ema_period + slope_bars:
        return 0

    closes = closed["close"]
    ema = closes.ewm(span=ema_period, adjust=False).mean()
    last_close = float(closes.iloc[-1])
    last_ema = float(ema.iloc[-1])
    prev_ema = float(ema.iloc[-1 - slope_bars])
    slope = last_ema - prev_ema

    if last_close > last_ema * (1.0 + deadband_pct) and slope >= 0.0:
        return 1
    if last_close < last_ema * (1.0 - deadband_pct) and slope <= 0.0:
        return -1
    return 0


def compute_mtf_alignment(
    klines_4h: pd.DataFrame,
    klines_1h: pd.DataFrame,
    klines_15m: pd.DataFrame,
) -> tuple[float, dict[str, int]]:
    b_4h = _compute_tf_bias(klines_4h)
    b_1h = _compute_tf_bias(klines_1h)
    b_15m = _compute_tf_bias(klines_15m)

    alignment = 0.50 * b_4h + 0.30 * b_1h + 0.20 * b_15m
    return round(alignment, 3), {"4H": b_4h, "1H": b_1h, "15m": b_15m}
