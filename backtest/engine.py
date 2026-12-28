# backtest/engine.py
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal
import numpy as np
import pandas as pd

from backtest.data_downloader import SymbolHistoricalData, to_epoch_ms
from data_engine.bybit_client import compute_atr
from schemas.state import (
    CycleDSPState,
    MetaState,
    NewsRiskState,
    Section1Context,
    TradePlan,
)
from section_1_context.cycles_dsp import _dominant_period_series, _roofing_filter
from section_1_context.derivatives import analyze_derivatives_flow
from section_1_context.liquidation_map import estimate_liquidation_map
from section_1_context.regime import analyze_regime, check_btc_veto
from section_2_technical.zone_cluster import build_section_2
from section_3_decision.ev_engine import (
    BYBIT_MAKER_FEE_PCT,
    BYBIT_TAKER_FEE_PCT,
    MARKET_SLIPPAGE_PCT,
    round_price,
)
from section_3_decision.strategies import decide_best_strategy

MS_15M = 15 * 60 * 1000
MS_1H = 60 * 60 * 1000
MS_4H = 4 * 60 * 60 * 1000


@dataclass
class SimulatedTrade:
    symbol: str
    eval_time_utc: str
    strategy: str
    direction: str
    entry_type: str
    entry_price: float
    stop_loss: float
    take_profit: float
    exit_price: float
    exit_reason: str
    bars_held: int
    rr_net: float
    estimated_wr: float
    ev_r_estimated: float
    realized_pnl_pct: float
    realized_r: float
    label: int  # 1 = vincente (realized_r > 0), 0 = perdente
    features: dict


def _precompute_causal_cycles(
    df: pd.DataFrame,
    delta: float = 0.3,
    min_period: int = 8,
    max_period: int = 48,
) -> dict[str, np.ndarray]:
    """Pipeline DSP strettamente causale barra per barra (zero lookahead)."""
    prices = df["close"].to_numpy(dtype=float)
    atr_arr = compute_atr(df, period=14).to_numpy(dtype=float)
    n = len(prices)

    x = _roofing_filter(prices, hp_period=max_period, lp_period=min_period)
    t_dom_arr = _dominant_period_series(x, min_period=min_period, max_period=max_period)

    in_phase = np.zeros(n, dtype=float)
    quadrature = np.zeros(n, dtype=float)
    phase_deg = np.zeros(n, dtype=float)
    amplitude = np.zeros(n, dtype=float)
    cycle_snr = np.zeros(n, dtype=float)

    for i in range(2, n):
        t_dom = float(np.clip(t_dom_arr[i], min_period, max_period))
        beta = math.cos(2.0 * math.pi / t_dom)
        gamma = 1.0 / math.cos(2.0 * math.pi * delta / t_dom)
        alpha = gamma - math.sqrt(max(gamma * gamma - 1.0, 0.0))

        in_phase[i] = (
            0.5 * (1.0 - alpha) * (x[i] - x[i - 2])
            + beta * (1.0 + alpha) * in_phase[i - 1]
            - alpha * in_phase[i - 2]
        )
        quadrature[i] = (t_dom / (2.0 * math.pi)) * (in_phase[i] - in_phase[i - 1])
        phase_deg[i] = math.degrees(math.atan2(quadrature[i], -in_phase[i])) % 360.0
        amplitude[i] = math.hypot(in_phase[i], quadrature[i])
        cycle_snr[i] = amplitude[i] / atr_arr[i] if atr_arr[i] > 1e-12 else 0.0

    return {
        "dominant_period": t_dom_arr,
        "phase_deg": phase_deg,
        "amplitude": amplitude,
        "cycle_snr": cycle_snr,
    }


def _cycle_state_at(
    arrays: dict[str, np.ndarray],
    idx: int,
    timeframe: str,
    efficiency_ratio: float,
) -> CycleDSPState:
    ph = round(float(arrays["phase_deg"][idx]), 1) % 360.0
    snr = float(arrays["cycle_snr"][idx])
    if ph < 90.0:
        quad = "EARLY_UP"
    elif ph < 180.0:
        quad = "LATE_UP"
    elif ph < 270.0:
        quad = "EARLY_DOWN"
    else:
        quad = "LATE_DOWN"

    return CycleDSPState(
        timeframe=timeframe,
        dominant_period_bars=round(float(arrays["dominant_period"][idx]), 2),
        phase_deg=ph,
        quadrant=quad,
        amplitude=round(float(arrays["amplitude"][idx]), 4),
        cycle_snr=round(snr, 3),
        cycle_reliable=(snr >= 0.5) and (efficiency_ratio < 0.55),
    )


def _append_dummy_open_bar(
    closed_df: pd.DataFrame, price: float, eval_ts: pd.Timestamp
) -> pd.DataFrame:
    """Appende barra fittizia a volume 0 per compatibilita 1:1 con df.iloc[:-1] del live."""
    dummy = pd.DataFrame(
        [
            {
                "timestamp": eval_ts,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": 0.0,
                "turnover": 0.0,
            }
        ]
    )
    return pd.concat([closed_df, dummy], ignore_index=True)


def _simulate_trade_outcome(
    df_15m: pd.DataFrame,
    signal_idx: int,
    direction: str,
    plan: TradePlan,
    max_hold_bars: int = 48,
    limit_fill_window: int = 2,
) -> tuple[bool, int, int, float, str, float, float]:
    """
    Simula l'esecuzione sulle candele 15m successive (signal_idx + 1 in poi).
    Conservativo:
      - verifica fill reale su plan.entry_price entro limit_fill_window barre;
      - sulla candela di fill verifica solo SL (evita TP ottimistici intrabar);
      - se SL e TP cadono nella stessa candela successiva, assume SL colpito per primo.
    Restituisce: (filled, entry_idx, exit_idx, exit_price, exit_reason, realized_pnl_pct, realized_r).
    """
    n = len(df_15m)
    entry_idx: int | None = None

    max_fill_idx = min(signal_idx + limit_fill_window, n - 1)
    for j in range(signal_idx + 1, max_fill_idx + 1):
        lo = float(df_15m["low"].iloc[j])
        hi = float(df_15m["high"].iloc[j])
        if lo <= plan.entry_price <= hi:
            entry_idx = j
            break

    if entry_idx is None:
        return False, signal_idx, signal_idx, plan.entry_price, "NO_FILL", 0.0, 0.0

    sl_net_pct = plan.sl_pct + plan.fee_roundtrip_loss_pct
    last_bar = min(entry_idx + max_hold_bars - 1, n - 1)

    for j in range(entry_idx, last_bar + 1):
        lo = float(df_15m["low"].iloc[j])
        hi = float(df_15m["high"].iloc[j])

        if direction == "LONG":
            hit_sl = lo <= plan.stop_loss
            hit_tp = hi >= plan.take_profit
        else:
            hit_sl = hi >= plan.stop_loss
            hit_tp = lo <= plan.take_profit

        if hit_sl:
            return True, entry_idx, j, plan.stop_loss, "SL", round(-sl_net_pct, 3), -1.0
        if hit_tp and j > entry_idx:
            tp_net_pct = plan.tp_pct - plan.fee_roundtrip_win_pct
            realized_r = tp_net_pct / sl_net_pct
            return True, entry_idx, j, plan.take_profit, "TP", round(tp_net_pct, 3), round(realized_r, 3)

    # Time-Stop (chiusura a mercato a fine finestra intraday)
    exit_price = float(df_15m["close"].iloc[last_bar])
    if direction == "LONG":
        gross_pct = (exit_price - plan.entry_price) / plan.entry_price * 100.0
    else:
        gross_pct = (plan.entry_price - exit_price) / plan.entry_price * 100.0

    entry_cost = BYBIT_MAKER_FEE_PCT if plan.entry_type == "LIMIT_POST_ONLY" else (BYBIT_TAKER_FEE_PCT + MARKET_SLIPPAGE_PCT)
    exit_cost = BYBIT_TAKER_FEE_PCT + MARKET_SLIPPAGE_PCT
    net_pct = gross_pct - entry_cost - exit_cost
    realized_r = net_pct / sl_net_pct
    return True, entry_idx, last_bar, exit_price, "TIME_STOP", round(net_pct, 3), round(realized_r, 3)


def run_symbol_backtest(
    data: SymbolHistoricalData,
    days: int = 45,
    step_bars: int = 1,
    max_hold_bars: int = 48,
    mode: Literal["active", "pending"] = "active",
    verbose: bool = True,
) -> tuple[list[SimulatedTrade], list[dict]]:
    """
    Walk-forward backtest zero-lookahead.
      - mode="active" : simula i segnali immediati SELECTED (TTL fill 2 barre = 30m)
      - mode="pending": simula il miglior Piano Limit Pendente su zona difesa (TTL fill 16 barre = 4h)
    """
    df15 = data.klines_15m.reset_index(drop=True)
    df1h = data.klines_1h.reset_index(drop=True)
    df4h = data.klines_4h.reset_index(drop=True)
    oi1h = data.oi_1h.reset_index(drop=True)
    fr = data.funding_hist.reset_index(drop=True)
    btc15 = data.btc_15m.reset_index(drop=True)
    btc4h = data.btc_4h.reset_index(drop=True)

    atr15_all = compute_atr(df15, period=14).to_numpy(dtype=float)
    atr1h_all = compute_atr(df1h, period=14).to_numpy(dtype=float)
    cyc4h_arr = _precompute_causal_cycles(df4h)
    cyc1h_arr = _precompute_causal_cycles(df1h)

    ts15_close = to_epoch_ms(df15["timestamp"]) + MS_15M
    ts1h_close = to_epoch_ms(df1h["timestamp"]) + MS_1H
    ts4h_close = to_epoch_ms(df4h["timestamp"]) + MS_4H
    ts_oi = to_epoch_ms(oi1h["timestamp"])
    ts_fr = to_epoch_ms(fr["timestamp"])
    ts_btc_close = to_epoch_ms(btc15["timestamp"]) + MS_15M
    ts_btc4h_close = to_epoch_ms(btc4h["timestamp"]) + MS_4H

    end_ms = int(ts15_close[-1])
    eval_start_ms = end_ms - days * 24 * MS_1H
    start_idx = max(int(np.searchsorted(ts15_close, eval_start_ms, side="left")), 205)
    end_idx = len(df15) - 3

    neutral_news = NewsRiskState(score=0.0, veto=False, active_events=[])
    trades: list[SimulatedTrade] = []
    ml_rows: list[dict] = []

    next_trade_allowed_idx = start_idx
    total_steps = max((end_idx - start_idx) // step_bars, 1)
    done_steps = 0
    next_pct_print = 20

    for i in range(start_idx, end_idx, step_bars):
        done_steps += 1
        if verbose:
            pct = int(done_steps * 100 / total_steps)
            if pct >= next_pct_print:
                print(f"   [{data.symbol}] progresso: {pct}% ({len(trades)} trade eseguiti)")
                next_pct_print += 20

        eval_ms = int(ts15_close[i])
        eval_ts = pd.to_datetime(eval_ms, unit="ms", utc=True)
        current_price = float(df15["close"].iloc[i])

        idx_1h = int(np.searchsorted(ts1h_close, eval_ms, side="right")) - 1
        idx_4h = int(np.searchsorted(ts4h_close, eval_ms, side="right")) - 1
        idx_oi = int(np.searchsorted(ts_oi, eval_ms, side="right")) - 1
        idx_fr = int(np.searchsorted(ts_fr, eval_ms, side="right")) - 1
        idx_btc = int(np.searchsorted(ts_btc_close, eval_ms, side="right")) - 1
        idx_btc4h = int(np.searchsorted(ts_btc4h_close, eval_ms, side="right")) - 1

        if idx_1h < 130 or idx_4h < 206 or idx_btc4h < 206 or idx_oi < 20 or idx_fr < 10 or idx_btc < 5:
            continue

        sl_15m = _append_dummy_open_bar(df15.iloc[max(0, i - 198) : i + 1], current_price, eval_ts)
        sl_1h = _append_dummy_open_bar(df1h.iloc[max(0, idx_1h - 248) : idx_1h + 1], current_price, eval_ts)
        sl_4h = _append_dummy_open_bar(df4h.iloc[max(0, idx_4h - 298) : idx_4h + 1], current_price, eval_ts)
        sl_btc4h = _append_dummy_open_bar(
            btc4h.iloc[max(0, idx_btc4h - 298) : idx_btc4h + 1],
            float(btc4h["close"].iloc[idx_btc4h]),
            eval_ts,
        )
        sl_oi = oi1h.iloc[max(0, idx_oi - 199) : idx_oi + 1]
        sl_fr = fr.iloc[max(0, idx_fr - 99) : idx_fr + 1]
        sl_btc = btc15.iloc[max(0, idx_btc - 5) : idx_btc + 1]

        atr_15m = float(atr15_all[i])
        atr_1h = float(atr1h_all[idx_1h])
        if atr_15m <= 1e-12 or atr_1h <= 1e-12:
            continue

        neutral_ob = {"bids": [(current_price, 1.0)], "asks": [(current_price, 1.0)]}

        # --- SEZIONE 1 ---
        regime = analyze_regime(sl_1h)
        btc_veto, btc_change = check_btc_veto(sl_btc)
        derivatives = analyze_derivatives_flow(sl_15m, sl_1h, neutral_ob, sl_oi, sl_fr)
        liq_map = estimate_liquidation_map(sl_1h, sl_oi)
        cycle_4h = _cycle_state_at(cyc4h_arr, idx_4h, "4H", regime.efficiency_ratio_1h)
        cycle_1h = _cycle_state_at(cyc1h_arr, idx_1h, "1H", regime.efficiency_ratio_1h)

        meta = MetaState(
            symbol=data.symbol,
            timestamp_utc=eval_ts.isoformat(),
            price=round_price(current_price),
            atr_15m=round_price(atr_15m),
            atr_1h=round_price(atr_1h),
        )
        sec1 = Section1Context(
            news_risk=neutral_news,
            btc_veto=btc_veto,
            btc_15m_change_pct=btc_change,
            derivatives_flow=derivatives,
            regime=regime,
            cycle_4h=cycle_4h,
            cycle_1h=cycle_1h,
            estimated_liquidations=liq_map,
        )

        # --- SEZIONE 2 ---
        sec2 = build_section_2(
            klines_15m=sl_15m,
            klines_1h=sl_1h,
            klines_4h=sl_4h,
            current_price=current_price,
            atr_15m=atr_15m,
            atr_1h=atr_1h,
            sec1=sec1,
            btc_klines_4h=sl_btc4h,
        )

        # --- SEZIONE 3 ---
        sec3 = decide_best_strategy(meta=meta, sec1=sec1, sec2=sec2)

        base_features = {
            "symbol": data.symbol,
            "eval_time_utc": eval_ts.isoformat(),
            "hour_utc": eval_ts.hour,
            "day_of_week": eval_ts.dayofweek,
            "atr_15m_pct": round(atr_15m / current_price * 100.0, 4),
            "er_1h": regime.efficiency_ratio_1h,
            "vr_1h": regime.volatility_ratio,
            "regime_state": regime.state,
            "btc_15m_change_pct": btc_change,
            "cvd_absorption_15m": derivatives.cvd_absorption_15m,
            "oi_delta_1h_pct": derivatives.oi_delta_1h_pct,
            "oi_quadrant": derivatives.oi_price_quadrant,
            "funding_zscore_30d": derivatives.funding_zscore_30d,
            "cycle_4h_period": cycle_4h.dominant_period_bars,
            "cycle_4h_phase_deg": cycle_4h.phase_deg,
            "cycle_4h_snr": cycle_4h.cycle_snr,
            "cycle_4h_reliable": int(cycle_4h.cycle_reliable),
            "cycle_1h_phase_deg": cycle_1h.phase_deg,
            "cycle_1h_snr": cycle_1h.cycle_snr,
            "cycle_1h_reliable": int(cycle_1h.cycle_reliable),
            "macro_bias_4h": sec2.macro_bias_4h,
            "btc_macro_bias_4h": sec2.btc_macro_bias_4h,
            "mtf_alignment": sec2.mtf_alignment,
            "vwap_zscore": sec2.vwap_zscore,
            "room_to_sup_atr": sec2.room_to_move_atr.to_nearest_support if sec2.room_to_move_atr.to_nearest_support is not None else -1.0,
            "room_to_res_atr": sec2.room_to_move_atr.to_nearest_resistance if sec2.room_to_move_atr.to_nearest_resistance is not None else -1.0,
        }

        if i < next_trade_allowed_idx:
            continue

        # --- MODALITA PENDING LIMIT ---
        if mode == "pending":
            if sec3.pending_plans:
                pp = sec3.pending_plans[0]
                plan = pp.trade_plan
                filled, entry_idx, exit_idx, exit_price, exit_reason, pnl_pct, real_r = _simulate_trade_outcome(
                    df15, i, pp.direction, plan, max_hold_bars=max_hold_bars, limit_fill_window=16
                )
                if filled:
                    row = {
                        **base_features,
                        "strategy": pp.strategy,
                        "direction": pp.direction,
                        "was_selected": 1,
                        "regime_fit": pp.regime_fit,
                        "rr_net": plan.rr_net,
                        "sl_pct": plan.sl_pct,
                        "tp_pct": plan.tp_pct,
                        "breakeven_wr": plan.breakeven_win_rate,
                        "estimated_wr": plan.estimated_win_rate,
                        "ev_r_estimated": plan.expected_value_r,
                        "bars_held": exit_idx - entry_idx,
                        "exit_reason": exit_reason,
                        "realized_pnl_pct": pnl_pct,
                        "realized_r": real_r,
                        "label": 1 if real_r > 0 else 0,
                    }
                    ml_rows.append(row)
                    trades.append(
                        SimulatedTrade(
                            symbol=data.symbol,
                            eval_time_utc=eval_ts.isoformat(),
                            strategy=pp.strategy,
                            direction=pp.direction,
                            entry_type=plan.entry_type,
                            entry_price=plan.entry_price,
                            stop_loss=plan.stop_loss,
                            take_profit=plan.take_profit,
                            exit_price=round_price(exit_price),
                            exit_reason=exit_reason,
                            bars_held=exit_idx - entry_idx,
                            rr_net=plan.rr_net,
                            estimated_wr=plan.estimated_win_rate,
                            ev_r_estimated=plan.expected_value_r,
                            realized_pnl_pct=pnl_pct,
                            realized_r=real_r,
                            label=1 if real_r > 0 else 0,
                            features=row,
                        )
                    )
                    next_trade_allowed_idx = exit_idx + 1
            continue

        # --- MODALITA ACTIVE (SELECTED IMMEDIATI) ---
        if sec3.action in ("LONG", "SHORT") and sec3.trade_plan is not None:
            plan = sec3.trade_plan
            filled, entry_idx, exit_idx, exit_price, exit_reason, pnl_pct, real_r = _simulate_trade_outcome(
                df15, i, sec3.action, plan, max_hold_bars=max_hold_bars, limit_fill_window=2
            )
            if filled:
                win_ev = next(e for e in sec3.evaluations if e.status == "SELECTED")
                row = {
                    **base_features,
                    "strategy": sec3.selected_strategy,
                    "direction": sec3.action,
                    "was_selected": 1,
                    "regime_fit": win_ev.regime_fit,
                    "rr_net": plan.rr_net,
                    "sl_pct": plan.sl_pct,
                    "tp_pct": plan.tp_pct,
                    "breakeven_wr": plan.breakeven_win_rate,
                    "estimated_wr": plan.estimated_win_rate,
                    "ev_r_estimated": plan.expected_value_r,
                    "bars_held": exit_idx - entry_idx,
                    "exit_reason": exit_reason,
                    "realized_pnl_pct": pnl_pct,
                    "realized_r": real_r,
                    "label": 1 if real_r > 0 else 0,
                }
                ml_rows.append(row)
                trades.append(
                    SimulatedTrade(
                        symbol=data.symbol,
                        eval_time_utc=eval_ts.isoformat(),
                        strategy=sec3.selected_strategy,
                        direction=sec3.action,
                        entry_type=plan.entry_type,
                        entry_price=plan.entry_price,
                        stop_loss=plan.stop_loss,
                        take_profit=plan.take_profit,
                        exit_price=round_price(exit_price),
                        exit_reason=exit_reason,
                        bars_held=exit_idx - entry_idx,
                        rr_net=plan.rr_net,
                        estimated_wr=plan.estimated_win_rate,
                        ev_r_estimated=plan.expected_value_r,
                        realized_pnl_pct=pnl_pct,
                        realized_r=real_r,
                        label=1 if real_r > 0 else 0,
                        features=row,
                    )
                )
                next_trade_allowed_idx = exit_idx + 1
                continue

        # Raccolta campioni ML aggiuntivi (solo non vetati quasi-qualificati)
        best_near = None
        for ev in sec3.evaluations:
            if (
                ev.status == "REJECTED"
                and ev.direction in ("LONG", "SHORT")
                and ev.trade_plan is not None
                and ev.regime_fit >= 0.35
                and ev.trade_plan.rr_net >= 1.15
            ):
                if best_near is None or ev.trade_plan.expected_value_r > best_near.trade_plan.expected_value_r:
                    best_near = ev

        if best_near is not None and best_near.trade_plan is not None:
            p = best_near.trade_plan
            filled, entry_idx, exit_idx, _, exit_reason, pnl_pct, real_r = _simulate_trade_outcome(
                df15, i, best_near.direction, p, max_hold_bars=max_hold_bars, limit_fill_window=2
            )
            if filled:
                ml_rows.append(
                    {
                        **base_features,
                        "strategy": best_near.strategy,
                        "direction": best_near.direction,
                        "was_selected": 0,
                        "regime_fit": best_near.regime_fit,
                        "rr_net": p.rr_net,
                        "sl_pct": p.sl_pct,
                        "tp_pct": p.tp_pct,
                        "breakeven_wr": p.breakeven_win_rate,
                        "estimated_wr": p.estimated_win_rate,
                        "ev_r_estimated": p.expected_value_r,
                        "bars_held": exit_idx - entry_idx,
                        "exit_reason": exit_reason,
                        "realized_pnl_pct": pnl_pct,
                        "realized_r": real_r,
                        "label": 1 if real_r > 0 else 0,
                    }
                )
                next_trade_allowed_idx = i + 4

    return trades, ml_rows