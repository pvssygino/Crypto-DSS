
# backtest/audit_oos.py
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

TRADES_PATH = Path("data") / "backtest_trades.csv"


def _stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "n": 0, "wr": 0.0, "est_wr": 0.0, "tot_r": 0.0,
            "avg_r": 0.0, "pf": 0.0, "max_dd": 0.0, "ret_dd": 0.0,
            "tp": 0, "sl": 0, "ts": 0,
        }
    r = df["realized_r"].to_numpy(dtype=float)
    wins = r[r > 0]
    losses = r[r <= 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = abs(float(losses.sum())) if len(losses) else 0.0
    pf = gw / gl if gl > 1e-12 else (99.0 if gw > 0 else 0.0)

    eq = np.cumsum(r)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float((peaks - eq).max()) if len(eq) else 0.0
    tot_r = float(r.sum())
    ret_dd = tot_r / max_dd if max_dd > 1e-12 else (99.0 if tot_r > 0 else 0.0)

    return {
        "n": len(r),
        "wr": float((r > 0).mean() * 100.0),
        "est_wr": float(df["estimated_wr"].mean() * 100.0),
        "tot_r": tot_r,
        "avg_r": float(r.mean()),
        "pf": pf,
        "max_dd": max_dd,
        "ret_dd": ret_dd,
        "tp": int((df["exit_reason"] == "TP").sum()),
        "sl": int((df["exit_reason"] == "SL").sum()),
        "ts": int((df["exit_reason"] == "TIME_STOP").sum()),
    }


def _simulate_concurrency_cap(df: pd.DataFrame, max_open: int | None) -> tuple[pd.DataFrame, int]:
    """
    Simula un portafoglio cronologico con tetto massimo di posizioni aperte
    contemporaneamente nella stessa direzione (max_open=None = nessun limite).
    Restituisce (DataFrame dei trade accettati, picco massimo di posizioni simultanee).
    """
    ordered = df.sort_values("open_ts").reset_index(drop=True)
    active_close_times: list[tuple[pd.Timestamp, str]] = []
    accepted_idx: list[int] = []
    peak_open = 0

    for idx, row in ordered.iterrows():
        now_ts = row["open_ts"]
        direction = row["direction"]

        # Rimuovi posizioni gia chiuse entro now_ts
        active_close_times = [(ct, d) for ct, d in active_close_times if ct > now_ts]
        same_dir_open = sum(1 for _, d in active_close_times if d == direction)

        if max_open is None or same_dir_open < max_open:
            accepted_idx.append(idx)
            active_close_times.append((row["close_ts"], direction))
            peak_open = max(peak_open, len(active_close_times))

    return ordered.iloc[accepted_idx].reset_index(drop=True), peak_open


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Train vs OOS sigillato e Correlazione Portafoglio")
    parser.add_argument("--trades", type=Path, default=TRADES_PATH)
    parser.add_argument(
        "--split-utc",
        type=str,
        default="2026-12-09T23:59:59Z",
        help="Timestamp UTC di fine In-Sample (tutto cio che e strettamente dopo e OOS sigillato)",
    )
    args = parser.parse_args()

    if not args.trades.exists():
        raise FileNotFoundError(f"File trade non trovato: {args.trades}")

    df = pd.read_csv(args.trades)
    df["open_ts"] = pd.to_datetime(df["eval_time_utc"], utc=True)
    hold_bars = np.maximum(df["bars_held"].astype(int), 1)
    df["close_ts"] = df["open_ts"] + pd.to_timedelta(hold_bars * 15, unit="m")
    df = df.sort_values("open_ts").reset_index(drop=True)

    split_ts = pd.Timestamp(args.split_utc)
    if split_ts.tzinfo is None:
        split_ts = split_ts.tz_localize("UTC")

    is_df = df[df["open_ts"] <= split_ts].reset_index(drop=True)
    oos_df = df[df["open_ts"] > split_ts].reset_index(drop=True)

    sep = "=" * 102
    sub = "-" * 102
    print("\n" + sep)
    print(f" AUDIT TRAIN (IS) vs OUT-OF-SAMPLE SIGILLATO (OOS) | Cutoff: {split_ts.strftime('%Y-%m-%d %H:%M UTC')}")
    print(f" Finestra dati: {df['open_ts'].min().strftime('%Y-%m-%d')} -> {df['open_ts'].max().strftime('%Y-%m-%d')} ({len(df)} trade totali)")
    print(sep)

    # 1. Confronto IS vs OOS
    print(" 1. CONFRONTO IN-SAMPLE vs OUT-OF-SAMPLE SIGILLATO")
    print(f" {'Periodo':<28} {'Trade':>6} {'WR Reale':>9} {'WR Stim':>8} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8} {'R/DD':>6}")
    print(" " + "-" * 96)
    for label, part in [
        ("IN-SAMPLE (<= 2026-12-09)", is_df),
        ("OUT-OF-SAMPLE (>= 2026-12-10)", oos_df),
        ("TOTALE (60 giorni)", df),
    ]:
        s = _stats(part)
        print(
            f" {label:<28} {s['n']:>6} {s['wr']:>8.1f}% {s['est_wr']:>7.1f}% "
            f"{s['tot_r']:>+8.2f}R {s['avg_r']:>+8.3f}R {s['pf']:>6.2f} {-s['max_dd']:>7.2f}R {s['ret_dd']:>6.2f}"
        )

    print(sub)

    # 2. Dettaglio OOS per Strategia e per Simbolo
    print(f" 2. DETTAGLIO OUT-OF-SAMPLE SIGILLATO ({len(oos_df)} trade)")
    if oos_df.empty:
        print("  Nessun trade nel periodo Out-Of-Sample.")
    else:
        print("  Per Strategia (OOS):")
        print(f"  {'Strategia':<26} {'Trade':>6} {'WR Reale':>9} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8}")
        print("  " + "-" * 78)
        for strat, grp in oos_df.groupby("strategy"):
            s = _stats(grp)
            print(
                f"  {strat:<26} {s['n']:>6} {s['wr']:>8.1f}% "
                f"{s['tot_r']:>+8.2f}R {s['avg_r']:>+8.3f}R {s['pf']:>6.2f} {-s['max_dd']:>7.2f}R"
            )

        print("\n  Per Simbolo (OOS):")
        print(f"  {'Simbolo':<12} {'Trade':>6} {'WR Reale':>9} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8}")
        print("  " + "-" * 64)
        for sym, grp in oos_df.groupby("symbol"):
            s = _stats(grp)
            print(
                f"  {sym:<12} {s['n']:>6} {s['wr']:>8.1f}% "
                f"{s['tot_r']:>+8.2f}R {s['avg_r']:>+8.3f}R {s['pf']:>6.2f} {-s['max_dd']:>7.2f}R"
            )

    print(sub)

    # 3. Consistenza Settimanale
    print(" 3. RENDIMENTO SETTIMANALE (verifica concentrazione vs costanza)")
    df["week"] = df["open_ts"].dt.tz_convert(None).dt.to_period("W").astype(str)
    print(f" {'Settimana':<24} {'Fase':<5} {'Trade':>6} {'WR %':>7} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6}")
    print(" " + "-" * 72)
    for wk, grp in df.groupby("week"):
        s = _stats(grp)
        phase = "OOS" if grp["open_ts"].min() > split_ts else ("MIX" if grp["open_ts"].max() > split_ts else "IS")
        print(
            f" {wk:<24} {phase:<5} {s['n']:>6} {s['wr']:>6.1f}% "
            f"{s['tot_r']:>+8.2f}R {s['avg_r']:>+8.3f}R {s['pf']:>6.2f}"
        )

    print(sub)

    # 4. Rischio di Correlazione & Portfolio Cap (posizioni simultanee stessa direzione)
    _, raw_peak = _simulate_concurrency_cap(df, max_open=None)
    print(f" 4. RISCHIO CORRELAZIONE & CAP POSIZIONI SIMULTANEE (Picco senza cap: {raw_peak} posizioni aperte insieme)")
    print(f" {'Cap Simultaneo':<28} {'Trade':>6} {'WR %':>7} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8} {'R/DD':>6} {'OOS R':>9}")
    print(" " + "-" * 98)
    for label, cap in [
        ("Nessun cap (illimitato)", None),
        ("Max 3 posizioni stessa dir.", 3),
        ("Max 2 posizioni stessa dir.", 2),
        ("Max 1 posizione stessa dir.", 1),
    ]:
        capped, _ = _simulate_concurrency_cap(df, max_open=cap)
        s_all = _stats(capped)
        s_oos = _stats(capped[capped["open_ts"] > split_ts])
        print(
            f" {label:<28} {s_all['n']:>6} {s_all['wr']:>6.1f}% "
            f"{s_all['tot_r']:>+8.2f}R {s_all['avg_r']:>+8.3f}R {s_all['pf']:>6.2f} "
            f"{-s_all['max_dd']:>7.2f}R {s_all['ret_dd']:>6.2f} {s_oos['tot_r']:>+8.2f}R"
        )

    print(sep)


if __name__ == "__main__":
    main()
