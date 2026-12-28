# section_3_decision/explainer.py
from __future__ import annotations

from schemas.state import SystemState


def render_cli_report(state: SystemState) -> str:
    m = state.meta
    s1 = state.section_1_context
    s2 = state.section_2_technical
    s3 = state.section_3_decision

    lines: list[str] = []
    sep = "=" * 96
    sub = "-" * 96

    lines.append(sep)
    lines.append(f" CRYPTO DSS REPORT | {m.symbol} (Bybit Linear) | Prezzo: {m.price} | {m.timestamp_utc[:19]}Z")
    lines.append(sep)

    lines.append(
        f" [SEZ 1] Regime: {s1.regime.state} (ER={s1.regime.efficiency_ratio_1h}, VR={s1.regime.volatility_ratio}) | "
        f"NewsRisk: {s1.news_risk.score} (Veto={s1.news_risk.veto}) | BTC 15m: {s1.btc_15m_change_pct:+.2f}%"
    )
    lines.append(
        f" [FLOW ] OBI: {s1.derivatives_flow.obi_1pct:+.3f} | CVD Abs: {s1.derivatives_flow.cvd_absorption_15m:+.3f} | "
        f"OI 1h: {s1.derivatives_flow.oi_delta_1h_pct:+.2f}% ({s1.derivatives_flow.oi_price_quadrant}) | "
        f"FR Z-score: {s1.derivatives_flow.funding_zscore_30d:+.2f}"
    )
    c4 = s1.cycle_4h
    lines.append(
        f" [CICLO] 4H: {c4.quadrant} ({c4.phase_deg} deg, T={c4.dominant_period_bars} barre, "
        f"SNR={c4.cycle_snr}, Affidabile={c4.cycle_reliable})"
    )
    lines.append(
        f" [SEZ 2] Macro 4H: {s2.macro_bias_4h:+d} (BTC: {s2.btc_macro_bias_4h:+d}) | "
        f"MTF: {s2.mtf_alignment:+.2f} {s2.timeframe_biases} | "
        f"VWAP: {s2.vwap_daily} (Z={s2.vwap_zscore:+.2f})"
    )
    lines.append(
        f" [ROOM ] ATR -> Sup: {s2.room_to_move_atr.to_nearest_support} | Res: {s2.room_to_move_atr.to_nearest_resistance}"
    )
    lines.append(sub)

    lines.append(f" VERDETTO IMMEDIATO: {s3.selected_strategy}  [AZIONE: {s3.action}]")
    lines.append(f" Sintesi           : {s3.explanation_summary}")
    if s3.trade_plan:
        tp = s3.trade_plan
        lines.append(
            f" Piano             : {tp.entry_type} @ {tp.entry_price} | SL: {tp.stop_loss} (-{tp.sl_pct}%) | "
            f"TP: {tp.take_profit} (+{tp.tp_pct}%)"
        )
        lines.append(
            f" Numeri            : R:R netto {tp.rr_net} | WR stimato {tp.estimated_win_rate*100:.1f}% "
            f"(Break-Even {tp.breakeven_win_rate*100:.1f}%) | EV: {tp.expected_value_pct:+.3f}% ({tp.expected_value_r:+.3f}R)"
        )
    lines.append(sub)

    if s3.pending_plans:
        lines.append(" PIANI LIMIT PENDENTI (Ordini Post-Only pronti sui livelli difesi):")
        for idx, pp in enumerate(s3.pending_plans, 1):
            p = pp.trade_plan
            lines.append(
                f"  [{idx}] {pp.strategy} | LIMIT @ {p.entry_price} (dist: {pp.distance_pct:.2f}% / {pp.distance_atr} ATR) | "
                f"SL: {p.stop_loss} (-{p.sl_pct}%) | TP: {p.take_profit} (+{p.tp_pct}%)"
            )
            lines.append(
                f"      RR_net: {p.rr_net:.2f} | WR stim: {p.estimated_win_rate*100:.1f}% (BE {p.breakeven_win_rate*100:.1f}%) | "
                f"EV: {p.expected_value_pct:+.3f}% ({p.expected_value_r:+.3f}R)"
            )
            lines.append(f"      Motivo: {pp.rationale}")
        lines.append(sub)

    lines.append(" CONFRONTO STRATEGIE IMMEDIATE (dopo Fee Bybit VIP 0 + Slippage)")
    header = f" {'Strategia':<27} {'Stato':<10} {'Fit':>5} {'RR_net':>7} {'WR st.':>7} {'WR BE':>7} {'EV %':>8} {'EV (R)':>8}"
    lines.append(header)
    lines.append(" " + "-" * 88)

    for ev in s3.evaluations:
        if ev.trade_plan:
            p = ev.trade_plan
            row = (
                f" {ev.strategy:<27} {ev.status:<10} {ev.regime_fit:>5.2f} "
                f"{p.rr_net:>7.2f} {p.estimated_win_rate*100:>6.1f}% {p.breakeven_win_rate*100:>6.1f}% "
                f"{p.expected_value_pct:>+7.3f}% {p.expected_value_r:>+7.3f}R"
            )
        else:
            row = f" {ev.strategy:<27} {ev.status:<10} {ev.regime_fit:>5.2f} {'-':>7} {'-':>7} {'-':>7} {'-':>8} {'-':>8}"
        lines.append(row)

    lines.append(sub)
    lines.append(" DETTAGLIO MOTIVAZIONI PER STRATEGIA:")
    for ev in s3.evaluations:
        lines.append(f" * {ev.strategy} [{ev.status}]")
        for pro in ev.reasons_pro:
            lines.append(f"     [+] {pro}")
        for con in ev.reasons_con:
            lines.append(f"     [-] {con}")

    if s3.watch_levels:
        lines.append(sub)
        lines.append(" LIVELLI CHIAVE DA MONITORARE:")
        for wl in s3.watch_levels:
            lines.append(f"  -> {wl}")

    lines.append(sep)
    return "\n".join(lines)