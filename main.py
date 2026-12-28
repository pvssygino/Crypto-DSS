# main.py
from __future__ import annotations

from datetime import datetime, timezone
import sys
import pandas as pd

from data_engine.bybit_client import BybitPublicClient, compute_atr
from schemas.state import MetaState, NewsRiskState, Section1Context, SystemState
from section_1_context.cycles_dsp import analyze_cycle_dsp
from section_1_context.derivatives import analyze_derivatives_flow
from section_1_context.liquidation_map import estimate_liquidation_map
from section_1_context.news_feed import analyze_news_risk
from section_1_context.regime import analyze_regime, check_btc_veto
from section_2_technical.zone_cluster import build_section_2
from section_3_decision.ev_engine import round_price
from section_3_decision.explainer import render_cli_report
from section_3_decision.strategies import decide_best_strategy


def run_analysis(
    symbol: str = "SOLUSDT",
    shared_news: NewsRiskState | None = None,
    shared_btc_15m: pd.DataFrame | None = None,
    shared_btc_4h: pd.DataFrame | None = None,
    ob_samples: int = 3,
) -> SystemState:
    symbol = symbol.upper()
    with BybitPublicClient() as client:
        klines_15m = client.get_klines(symbol, interval="15", limit=200)
        klines_1h = client.get_klines(symbol, interval="60", limit=250)
        klines_4h = client.get_klines(symbol, interval="240", limit=300)
        ob_snapshots = client.get_orderbook_snapshots(
            symbol, limit=200, samples=ob_samples, interval_sec=0.6
        )
        oi_1h = client.get_open_interest(symbol, interval_time="1h", limit=200)
        funding_hist = client.get_funding_history(symbol, limit=100)

        if symbol == "BTCUSDT":
            btc_15m = klines_15m
            btc_4h = klines_4h
        else:
            btc_15m = (
                shared_btc_15m
                if shared_btc_15m is not None
                else client.get_klines("BTCUSDT", interval="15", limit=10)
            )
            btc_4h = (
                shared_btc_4h
                if shared_btc_4h is not None
                else client.get_klines("BTCUSDT", interval="240", limit=300)
            )

    current_price = float(klines_15m["close"].iloc[-1])
    atr_15m = float(compute_atr(klines_15m.iloc[:-1], period=14).iloc[-1])
    atr_1h = float(compute_atr(klines_1h.iloc[:-1], period=14).iloc[-1])

    # Sezione 1
    regime = analyze_regime(klines_1h)
    btc_veto, btc_change = check_btc_veto(btc_15m)
    derivatives = analyze_derivatives_flow(
        klines_15m, klines_1h, ob_snapshots, oi_1h, funding_hist
    )
    liq_map = estimate_liquidation_map(klines_1h, oi_1h)
    cycle_4h = analyze_cycle_dsp(klines_4h, timeframe="4H", efficiency_ratio=regime.efficiency_ratio_1h)
    cycle_1h = analyze_cycle_dsp(klines_1h, timeframe="1H", efficiency_ratio=regime.efficiency_ratio_1h)
    news = shared_news if shared_news is not None else analyze_news_risk()

    meta = MetaState(
        symbol=symbol,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        price=round_price(current_price),
        atr_15m=round_price(atr_15m),
        atr_1h=round_price(atr_1h),
    )
    sec1 = Section1Context(
        news_risk=news,
        btc_veto=btc_veto,
        btc_15m_change_pct=btc_change,
        derivatives_flow=derivatives,
        regime=regime,
        cycle_4h=cycle_4h,
        cycle_1h=cycle_1h,
        estimated_liquidations=liq_map,
    )

    # Sezione 2
    sec2 = build_section_2(
        klines_15m=klines_15m,
        klines_1h=klines_1h,
        klines_4h=klines_4h,
        current_price=current_price,
        atr_15m=atr_15m,
        atr_1h=atr_1h,
        sec1=sec1,
        btc_klines_4h=btc_4h,
    )

    # Sezione 3
    sec3 = decide_best_strategy(meta=meta, sec1=sec1, sec2=sec2)

    return SystemState(
        meta=meta,
        section_1_context=sec1,
        section_2_technical=sec2,
        section_3_decision=sec3,
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    as_json = "--json" in args
    sym_args = [a for a in args if not a.startswith("--")]
    sym = sym_args[0] if sym_args else "SOLUSDT"

    state = run_analysis(sym)
    if as_json:
        print(state.model_dump_json(indent=2))
    else:
        print(render_cli_report(state))