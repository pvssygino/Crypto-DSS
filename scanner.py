# scanner.py
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import sys
import time

from data_engine.bybit_client import BybitPublicClient
from main import run_analysis
from schemas.state import PendingLimitSetup, SystemState
from section_1_context.news_feed import analyze_news_risk
from section_3_decision.explainer import render_cli_report

DEFAULT_WATCHLIST = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "SUIUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "DOGEUSDT",
    "ARBUSDT",
    "OPUSDT",
    "NEARUSDT",
    "ADAUSDT",
]


def scan_watchlist(
    symbols: list[str],
    max_workers: int = 4,
) -> tuple[list[SystemState], list[tuple[str, str]]]:
    # Scarica News, BTC 15m e BTC 4H una sola volta per tutta la scansione
    shared_news = analyze_news_risk()
    with BybitPublicClient() as client:
        shared_btc_15m = client.get_klines("BTCUSDT", interval="15", limit=10)
        shared_btc_4h = client.get_klines("BTCUSDT", interval="240", limit=300)

    results: list[SystemState] = []
    errors: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                run_analysis,
                sym,
                shared_news=shared_news,
                shared_btc_15m=shared_btc_15m,
                shared_btc_4h=shared_btc_4h,
            ): sym
            for sym in symbols
        }
        for fut in as_completed(future_map):
            sym = future_map[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append((sym, str(exc)))

    order = {s.upper(): idx for idx, s in enumerate(symbols)}
    results.sort(key=lambda st: order.get(st.meta.symbol, 999))
    return results, errors


def render_scan_summary(
    states: list[SystemState],
    errors: list[tuple[str, str]],
    elapsed_sec: float,
) -> str:
    lines: list[str] = []
    sep = "=" * 112
    sub = "-" * 112

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    news_info = states[0].section_1_context.news_risk if states else None
    btc_chg = states[0].section_1_context.btc_15m_change_pct if states else 0.0
    btc_veto = states[0].section_1_context.btc_veto if states else False
    btc_macro = states[0].section_2_technical.btc_macro_bias_4h if states else 0

    lines.append(sep)
    lines.append(f" CRYPTO DSS MULTI-COIN SCANNER v3 | {len(states)} coin analizzate in {elapsed_sec:.1f}s | {now_utc}")
    if news_info:
        lines.append(
            f" Contesto Globale -> NewsRisk: {news_info.score} (Veto={news_info.veto}) | "
            f"BTC 15m: {btc_chg:+.2f}% (Veto={btc_veto}) | BTC Macro 4H EMA200: {btc_macro:+d}"
        )
    lines.append(sep)

    # 1. Segnali Attivi Immediati
    active = [s for s in states if s.section_3_decision.action in ("LONG", "SHORT") and s.section_3_decision.trade_plan]
    active.sort(key=lambda s: s.section_3_decision.trade_plan.expected_value_r, reverse=True)  # type: ignore[union-attr]

    lines.append(f" [A] SEGNALI ATTIVI IMMEDIATI ({len(active)})")
    if active:
        lines.append(
            f" {'Simbolo':<10} {'Strategia':<26} {'Entry':>10} {'SL':>10} {'TP':>10} {'RR_net':>7} {'WR st.':>7} {'EV (R)':>8}"
        )
        lines.append(" " + "-" * 96)
        for st in active:
            tp = st.section_3_decision.trade_plan
            assert tp is not None
            lines.append(
                f" {st.meta.symbol:<10} {st.section_3_decision.selected_strategy:<26} "
                f"{tp.entry_price:>10.5g} {tp.stop_loss:>10.5g} {tp.take_profit:>10.5g} "
                f"{tp.rr_net:>7.2f} {tp.estimated_win_rate*100:>6.1f}% {tp.expected_value_r:>+7.3f}R"
            )
    else:
        lines.append("  Nessun ingresso immediato ad EV positivo in questo minuto.")

    lines.append(sub)

    # 2. Migliori Piani Limit Pendenti
    all_pending: list[tuple[SystemState, PendingLimitSetup]] = []
    for st in states:
        for pp in st.section_3_decision.pending_plans:
            all_pending.append((st, pp))
    all_pending.sort(key=lambda x: x[1].trade_plan.expected_value_r, reverse=True)

    lines.append(f" [B] MIGLIORI PIANI LIMIT PENDENTI ({len(all_pending)} trovati - Top 8 per EV_R)")
    if all_pending:
        lines.append(
            f" {'Simbolo':<10} {'Strategia':<23} {'Prezzo':>9} {'Limit':>9} {'Dist%':>6} "
            f"{'SL':>9} {'TP':>9} {'RR':>5} {'EV (R)':>8}  {'Fonti Zona'}"
        )
        lines.append(" " + "-" * 106)
        for st, pp in all_pending[:8]:
            p = pp.trade_plan
            src = ",".join(pp.zone_sources[:3])
            lines.append(
                f" {st.meta.symbol:<10} {pp.strategy:<23} {st.meta.price:>9.5g} {p.entry_price:>9.5g} "
                f"{pp.distance_pct:>5.2f}% {p.stop_loss:>9.5g} {p.take_profit:>9.5g} "
                f"{p.rr_net:>5.2f} {p.expected_value_r:>+7.3f}R  {src}"
            )
    else:
        lines.append("  Nessun ordine Limit pendente qualificato sulla watchlist.")

    lines.append(sub)

    # 3. Panoramica Completa Watchlist
    lines.append(" [C] PANORAMICA WATCHLIST")
    lines.append(
        f" {'Simbolo':<10} {'Prezzo':>10} {'Regime':<14} {'ER':>5} {'Mac4H':>5} {'MTF':>6} "
        f"{'Ciclo 4H':<16} {'Verdetto':<22} {'Top EV(R)':>9}"
    )
    lines.append(" " + "-" * 108)
    for st in states:
        s1 = st.section_1_context
        s2 = st.section_2_technical
        s3 = st.section_3_decision
        c4 = s1.cycle_4h
        cyc_str = f"{c4.quadrant}*" if c4.cycle_reliable else f"{c4.quadrant}"

        if s3.trade_plan:
            top_ev = f"{s3.trade_plan.expected_value_r:+.2f}R"
        elif s3.pending_plans:
            top_ev = f"{s3.pending_plans[0].trade_plan.expected_value_r:+.2f}R(L)"
        else:
            top_ev = "-"

        lines.append(
            f" {st.meta.symbol:<10} {st.meta.price:>10.5g} {s1.regime.state:<14} "
            f"{s1.regime.efficiency_ratio_1h:>5.2f} {s2.macro_bias_4h:>+5d} {s2.mtf_alignment:>+6.2f} "
            f"{cyc_str:<16} {s3.selected_strategy:<22} {top_ev:>9}"
        )

    lines.append("  (Mac4H = 4H EMA200 | * = ciclo 4H affidabile | (L) = miglior EV su piano Limit pendente)")

    if errors:
        lines.append(sub)
        lines.append(" ERRORI DI SCANSIONE:")
        for sym, msg in errors:
            lines.append(f"  [!] {sym}: {msg}")

    lines.append(sep)
    return "\n".join(lines)


if __name__ == "__main__":
    args = sys.argv[1:]
    show_detail = "--detail" in args
    custom_syms = [a.upper() for a in args if not a.startswith("--")]
    watchlist = custom_syms if custom_syms else DEFAULT_WATCHLIST

    t0 = time.perf_counter()
    states, errors = scan_watchlist(watchlist)
    elapsed = time.perf_counter() - t0

    print(render_scan_summary(states, errors, elapsed))

    if show_detail and states:
        def _rank_key(st: SystemState) -> float:
            if st.section_3_decision.trade_plan:
                return 100.0 + st.section_3_decision.trade_plan.expected_value_r
            if st.section_3_decision.pending_plans:
                return st.section_3_decision.pending_plans[0].trade_plan.expected_value_r
            return -999.0

        best = max(states, key=_rank_key)
        print("\n>>> REPORT DETTAGLIATO MIGLIOR OPPORTUNITA:", best.meta.symbol)
        print(render_cli_report(best))