# run_backtest.py
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
import pandas as pd

from backtest.data_downloader import WARMUP_DAYS, load_symbol_history
from backtest.engine import SimulatedTrade, run_symbol_backtest

DEFAULT_BACKTEST_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "OPUSDT"]


def _compute_metrics(trades: list[SimulatedTrade]) -> dict:
    if not trades:
        return {
            "count": 0, "win_rate": 0.0, "est_wr": 0.0, "total_r": 0.0,
            "avg_r": 0.0, "profit_factor": 0.0, "max_dd_r": 0.0,
            "tp_cnt": 0, "sl_cnt": 0, "ts_cnt": 0,
        }

    r_vals = np.array([t.realized_r for t in trades], dtype=float)
    wins = r_vals[r_vals > 0]
    losses = r_vals[r_vals <= 0]

    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = abs(float(losses.sum())) if len(losses) else 0.0
    pf = gross_win / gross_loss if gross_loss > 1e-12 else (99.0 if gross_win > 0 else 0.0)

    equity = np.cumsum(r_vals)
    peaks = np.maximum.accumulate(np.insert(equity, 0, 0.0))[1:]
    drawdowns = peaks - equity
    max_dd_r = float(drawdowns.max()) if len(drawdowns) else 0.0

    return {
        "count": len(trades),
        "win_rate": float((r_vals > 0).mean() * 100.0),
        "est_wr": float(np.mean([t.estimated_wr for t in trades]) * 100.0),
        "total_r": float(r_vals.sum()),
        "avg_r": float(r_vals.mean()),
        "profit_factor": pf,
        "max_dd_r": max_dd_r,
        "tp_cnt": sum(1 for t in trades if t.exit_reason == "TP"),
        "sl_cnt": sum(1 for t in trades if t.exit_reason == "SL"),
        "ts_cnt": sum(1 for t in trades if t.exit_reason == "TIME_STOP"),
    }


def print_backtest_report(
    trades: list[SimulatedTrade],
    ml_rows_count: int,
    symbols: list[str],
    days: int,
    mode: str,
    elapsed_sec: float,
) -> None:
    trades_sorted = sorted(trades, key=lambda t: t.eval_time_utc)
    overall = _compute_metrics(trades_sorted)

    sep = "=" * 102
    sub = "-" * 102
    print("\n" + sep)
    print(
        f" CRYPTO DSS WALK-FORWARD BACKTEST v3 [{mode.upper()}] | {', '.join(symbols)} | "
        f"{days} giorni | {elapsed_sec:.1f}s"
    )
    print(" Nota: Filtro Macro 4H EMA200 (Coin+BTC), OB storico neutro, risoluzione intrabar conservativa")
    print(sep)

    if overall["count"] == 0:
        print(" Nessun trade eseguito nel periodo (dataset ML raccolto:", ml_rows_count, "righe).")
        print(sep)
        return

    print(
        f" RISULTATO COMPLESSIVO ({overall['count']} trade) -> "
        f"Totale: {overall['total_r']:+.2f}R | Media: {overall['avg_r']:+.3f}R/trade | "
        f"Profit Factor: {overall['profit_factor']:.2f} | Max DD: -{overall['max_dd_r']:.2f}R"
    )
    print(
        f" ACCURATEZZA & USCITE -> "
        f"Win Rate REALE: {overall['win_rate']:.1f}% (vs stimato dal motore: {overall['est_wr']:.1f}%) | "
        f"TP: {overall['tp_cnt']} | SL: {overall['sl_cnt']} | Time-Stop: {overall['ts_cnt']}"
    )
    print(sub)

    by_strat: dict[str, list[SimulatedTrade]] = defaultdict(list)
    for t in trades_sorted:
        by_strat[t.strategy].append(t)

    print(" BREAKDOWN PER STRATEGIA:")
    print(f" {'Strategia':<28} {'Trade':>6} {'WR Reale':>9} {'WR Stim':>8} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8}")
    print(" " + "-" * 92)
    for strat in sorted(by_strat.keys()):
        m = _compute_metrics(by_strat[strat])
        print(
            f" {strat:<28} {m['count']:>6} {m['win_rate']:>8.1f}% {m['est_wr']:>7.1f}% "
            f"{m['total_r']:>+8.2f}R {m['avg_r']:>+8.3f}R {m['profit_factor']:>6.2f} {-m['max_dd_r']:>7.2f}R"
        )

    print(sub)

    by_sym: dict[str, list[SimulatedTrade]] = defaultdict(list)
    for t in trades_sorted:
        by_sym[t.symbol].append(t)

    print(" BREAKDOWN PER SIMBOLO:")
    print(f" {'Simbolo':<12} {'Trade':>6} {'WR Reale':>9} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8}")
    print(" " + "-" * 66)
    for sym in symbols:
        m = _compute_metrics(by_sym.get(sym, []))
        print(
            f" {sym:<12} {m['count']:>6} {m['win_rate']:>8.1f}% "
            f"{m['total_r']:>+8.2f}R {m['avg_r']:>+8.3f}R {m['profit_factor']:>6.2f} {-m['max_dd_r']:>7.2f}R"
        )

    print(sub)
    suffix = "" if mode == "active" else f"_{mode}"
    print(f" DATASET AI esportato in : data\\ml_dataset{suffix}.csv ({ml_rows_count} campioni totali)")
    print(f" LOG TRADE esportato in  : data\\backtest_trades{suffix}.csv ({overall['count']} trade)")
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-Forward Backtester v3 per Crypto DSS (Bybit)")
    parser.add_argument("symbols", nargs="*", default=DEFAULT_BACKTEST_SYMBOLS, help="Simboli da testare")
    parser.add_argument("--days", type=int, default=45, help="Giorni di test effettivi (escluso warmup)")
    parser.add_argument("--step", type=int, default=2, help="Passo in barre 15m (1=15m, 2=30m, 4=1h)")
    parser.add_argument("--mode", choices=["active", "pending"], default="active", help="active=ingressi immediati, pending=ordini Limit su zone")
    parser.add_argument("--refresh", action="store_true", help="Forza riscaricamento cache da Bybit")
    args = parser.parse_args()

    symbols = [s.upper() for s in args.symbols]
    all_trades: list[SimulatedTrade] = []
    all_ml_rows: list[dict] = []

    t0 = time.perf_counter()
    for sym in symbols:
        print(f"\n>>> Scaricamento / caricamento cache per {sym} ({args.days}g + {WARMUP_DAYS}g warmup)...")
        hist = load_symbol_history(sym, days=args.days, refresh=args.refresh)
        print(f"   Avvio simulazione walk-forward [{args.mode.upper()}] su {sym} (step={args.step * 15}m)...")
        trades, ml_rows = run_symbol_backtest(
            hist, days=args.days, step_bars=args.step, mode=args.mode, verbose=True
        )
        all_trades.extend(trades)
        all_ml_rows.extend(ml_rows)

    elapsed = time.perf_counter() - t0

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.mode == "active" else f"_{args.mode}"
    if all_ml_rows:
        pd.DataFrame(all_ml_rows).to_csv(out_dir / f"ml_dataset{suffix}.csv", index=False)
    if all_trades:
        pd.DataFrame(
            [
                {
                    "symbol": t.symbol,
                    "eval_time_utc": t.eval_time_utc,
                    "strategy": t.strategy,
                    "direction": t.direction,
                    "entry_type": t.entry_type,
                    "entry_price": t.entry_price,
                    "stop_loss": t.stop_loss,
                    "take_profit": t.take_profit,
                    "exit_price": t.exit_price,
                    "exit_reason": t.exit_reason,
                    "bars_held": t.bars_held,
                    "rr_net": t.rr_net,
                    "estimated_wr": t.estimated_wr,
                    "realized_pnl_pct": t.realized_pnl_pct,
                    "realized_r": t.realized_r,
                    "label": t.label,
                }
                for t in sorted(all_trades, key=lambda x: x.eval_time_utc)
            ]
        ).to_csv(out_dir / f"backtest_trades{suffix}.csv", index=False)

    print_backtest_report(all_trades, len(all_ml_rows), symbols, args.days, args.mode, elapsed)


if __name__ == "__main__":
    main()