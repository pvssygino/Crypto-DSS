# section_3_decision/ev_engine.py
from __future__ import annotations

from typing import Literal
from schemas.state import TradePlan

# Fee ufficiali Bybit VIP 0 Linear Perpetuals (in percentuale, es. 0.02 = 0.02%)
BYBIT_MAKER_FEE_PCT = 0.02
BYBIT_TAKER_FEE_PCT = 0.055
MARKET_SLIPPAGE_PCT = 0.015

StrategyFamily = Literal["MEAN_REVERSION", "TREND_PULLBACK", "VOLATILITY_BREAKOUT"]

_FAMILY_PARAMS: dict[StrategyFamily, tuple[float, float, float]] = {
    # (neutral_fit, edge_slope, max_win_rate)
    "MEAN_REVERSION": (0.30, 0.65, 0.72),
    "TREND_PULLBACK": (0.32, 0.62, 0.65),
    "VOLATILITY_BREAKOUT": (0.35, 0.60, 0.58),
}


def round_price(price: float) -> float:
    """Arrotondamento dinamico per non distorcere entry/SL su altcoin < $0.50."""
    ap = abs(price)
    if ap >= 1000.0:
        return round(price, 2)
    if ap >= 1.0:
        return round(price, 4)
    if ap >= 0.05:
        return round(price, 5)
    return round(price, 6)


def estimate_geometry_win_rate(
    rr_gross: float,
    regime_fit: float,
    strategy_family: StrategyFamily,
) -> float:
    """
    Ancora il Win Rate alla probabilita di random walk 1 / (1 + RR_gross),
    modulata dall'edge del contesto e da un decadimento per target estremi (RR > 4).
    """
    neutral_fit, slope, max_wr = _FAMILY_PARAMS[strategy_family]
    raw_edge = (regime_fit - neutral_fit) * slope
    distance_decay = 1.0 / (1.0 + 0.12 * max(rr_gross - 4.0, 0.0))
    eff_edge = raw_edge * distance_decay if raw_edge > 0 else raw_edge

    numerator = max(1.0 + eff_edge, 0.40)
    p = numerator / (1.0 + rr_gross)
    return min(max(p, 0.05), max_wr)


def build_trade_plan(
    direction: Literal["LONG", "SHORT"],
    entry_type: Literal["LIMIT_POST_ONLY", "MARKET_TAKER"],
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    regime_fit: float,
    strategy_family: StrategyFamily = "MEAN_REVERSION",
    override_win_rate: float | None = None,
) -> TradePlan | None:
    """Calcola R:R netto, Win Rate di break-even, WR ancorato alla geometria, EV% ed EV(R)."""
    if entry_price <= 0:
        return None

    if direction == "LONG":
        if stop_loss >= entry_price or take_profit <= entry_price:
            return None
        sl_gross_pct = (entry_price - stop_loss) / entry_price * 100.0
        tp_gross_pct = (take_profit - entry_price) / entry_price * 100.0
    else:
        if stop_loss <= entry_price or take_profit >= entry_price:
            return None
        sl_gross_pct = (stop_loss - entry_price) / entry_price * 100.0
        tp_gross_pct = (entry_price - take_profit) / entry_price * 100.0

    if sl_gross_pct < 0.25 or tp_gross_pct < 0.25:
        return None

    if entry_type == "LIMIT_POST_ONLY":
        c_win = BYBIT_MAKER_FEE_PCT + BYBIT_MAKER_FEE_PCT
        c_loss = BYBIT_MAKER_FEE_PCT + BYBIT_TAKER_FEE_PCT + MARKET_SLIPPAGE_PCT
    else:
        c_win = BYBIT_TAKER_FEE_PCT + MARKET_SLIPPAGE_PCT + BYBIT_MAKER_FEE_PCT
        c_loss = 2.0 * (BYBIT_TAKER_FEE_PCT + MARKET_SLIPPAGE_PCT)

    tp_net_pct = tp_gross_pct - c_win
    sl_net_pct = sl_gross_pct + c_loss
    if tp_net_pct <= 0 or sl_net_pct <= 0:
        return None

    rr_gross = tp_gross_pct / sl_gross_pct
    rr_net = tp_net_pct / sl_net_pct
    breakeven_wr = 1.0 / (1.0 + rr_net)

    p = (
        min(max(override_win_rate, 0.05), 0.90)
        if override_win_rate is not None
        else estimate_geometry_win_rate(rr_gross, regime_fit, strategy_family)
    )

    ev_pct = p * tp_net_pct - (1.0 - p) * sl_net_pct
    ev_r = ev_pct / sl_net_pct

    return TradePlan(
        entry_type=entry_type,
        entry_price=round_price(entry_price),
        stop_loss=round_price(stop_loss),
        take_profit=round_price(take_profit),
        sl_pct=round(sl_gross_pct, 3),
        tp_pct=round(tp_gross_pct, 3),
        fee_roundtrip_win_pct=round(c_win, 3),
        fee_roundtrip_loss_pct=round(c_loss, 3),
        rr_net=round(rr_net, 2),
        breakeven_win_rate=round(breakeven_wr, 3),
        estimated_win_rate=round(p, 3),
        expected_value_pct=round(ev_pct, 3),
        expected_value_r=round(ev_r, 3),
    )
