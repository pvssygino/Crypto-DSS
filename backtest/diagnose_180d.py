# backtest/diagnose_180d.py
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ML_DATASET_PATH = Path("data") / "ml_dataset.csv"


def _stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0, "wr": 0.0, "tot_r": 0.0, "avg_r": 0.0, "pf": 0.0, "max_dd": 0.0, "ret_dd": 0.0}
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
        "tot_r": tot_r,
        "avg_r": float(r.mean()),
        "pf": pf,
        "max_dd": max_dd,
        "ret_dd": ret_dd,
    }


def _print_buckets(df: pd.DataFrame, col: str, title: str) -> None:
    print(f"\n {title}")
    print(f" {'Fascia':<26} {'Trade':>6} {'WR %':>7} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8}")
    print(" " + "-" * 76)
    for key, grp in df.groupby(col, observed=False):
        if grp.empty:
            continue
        s = _stats(grp)
        print(
            f" {str(key):<26} {s['n']:>6} {s['wr']:>6.1f}% "
            f"{s['tot_r']:>+8.2f}R {s['avg_r']:>+8.3f}R {s['pf']:>6.2f} {-s['max_dd']:>7.2f}R"
        )


def _cap_concurrency(df: pd.DataFrame, max_open: int | None) -> tuple[pd.DataFrame, int]:
    ordered = df.sort_values("open_ts").reset_index(drop=True)
    active: list[tuple[pd.Timestamp, str]] = []
    keep: list[int] = []
    peak = 0
    for idx, row in ordered.iterrows():
        now_ts = row["open_ts"]
        direction = row["direction"]
        active = [(ct, d) for ct, d in active if ct > now_ts]
        same_dir = sum(1 for _, d in active if d == direction)
        if max_open is None or same_dir < max_open:
            keep.append(idx)
            active.append((row["close_ts"], direction))
            peak = max(peak, len(active))
    return ordered.iloc[keep].reset_index(drop=True), peak


def main() -> None:
    df = pd.read_csv(ML_DATASET_PATH)
    sel = df[df["was_selected"] == 1].copy()
    sel["open_ts"] = pd.to_datetime(sel["eval_time_utc"], utc=True)
    sel["close_ts"] = sel["open_ts"] + pd.to_timedelta(np.maximum(sel["bars_held"].astype(int), 1) * 15, unit="m")
    sel = sel.sort_values("open_ts").reset_index(drop=True)

    sep = "=" * 98
    sub = "-" * 98
    print("\n" + sep)
    print(f" DIAGNOSTICA 180 GIORNI | {len(sel)} trade SELECTED ({sel['open_ts'].min().strftime('%Y-%m-%d')} -> {sel['open_ts'].max().strftime('%Y-%m-%d')})")
    print(sep)

    # 1. Rendimento Mensile (Portafoglio Completo vs Senza TREND_PULLBACK_SHORT)
    sel["month"] = sel["open_ts"].dt.tz_convert(None).dt.to_period("M").astype(str)
    print(" 1. CURVA MENSILE (Tutti i trade vs Core senza TREND_PULLBACK_SHORT)")
    print(f" {'Mese':<10} | {'Tutti N':>7} {'Tot R':>9} {'PF':>5} | {'Core N':>6} {'Core R':>9} {'PF':>5} | {'TPS N':>5} {'TPS R':>9}")
    print(" " + "-" * 84)
    for m, grp in sel.groupby("month"):
        s_all = _stats(grp)
        s_core = _stats(grp[grp["strategy"] != "TREND_PULLBACK_SHORT"])
        s_tps = _stats(grp[grp["strategy"] == "TREND_PULLBACK_SHORT"])
        print(
            f" {m:<10} | {s_all['n']:>7} {s_all['tot_r']:>+8.2f}R {s_all['pf']:>5.2f} | "
            f"{s_core['n']:>6} {s_core['tot_r']:>+8.2f}R {s_core['pf']:>5.2f} | "
            f"{s_tps['n']:>5} {s_tps['tot_r']:>+8.2f}R"
        )

    print(sub)

    # 2. Cap Correlazione su 180 giorni (Portafoglio Completo e Core)
    _, raw_peak = _cap_concurrency(sel, None)
    print(f" 2. CAP POSIZIONI SIMULTANEE SU 180 GIORNI (Picco senza cap: {raw_peak} posizioni insieme)")
    print(f" {'Configurazione':<38} {'Trade':>6} {'WR %':>7} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8} {'R/DD':>6}")
    print(" " + "-" * 94)
    core_df = sel[sel["strategy"] != "TREND_PULLBACK_SHORT"].copy()
    for label, source, cap in [
        ("Tutti (nessun cap)", sel, None),
        ("Tutti (Max 3 stessa dir.)", sel, 3),
        ("Tutti (Max 2 stessa dir.)", sel, 2),
        ("Tutti (Max 1 stessa dir.)", sel, 1),
        ("Core senza TPS (nessun cap)", core_df, None),
        ("Core senza TPS (Max 2 stessa dir.)", core_df, 2),
    ]:
        capped, _ = _cap_concurrency(source, cap)
        s = _stats(capped)
        print(
            f" {label:<38} {s['n']:>6} {s['wr']:>6.1f}% "
            f"{s['tot_r']:>+8.2f}R {s['avg_r']:>+8.3f}R {s['pf']:>6.2f} {-s['max_dd']:>7.2f}R {s['ret_dd']:>6.2f}"
        )

    print(sub)

    # 3. Anatomia di TREND_PULLBACK_SHORT (204 trade) vs TREND_PULLBACK_LONG (97 trade)
    tps = sel[sel["strategy"] == "TREND_PULLBACK_SHORT"].copy()
    print(f" 3. ANATOMIA DI TREND_PULLBACK_SHORT ({len(tps)} trade, MaxDD -51.46R)")

    tps["vwap_bin"] = pd.cut(
        tps["vwap_zscore"],
        bins=[-99.0, -1.5, -0.5, 0.5, 1.5, 99.0],
        labels=["<-1.5 (Ipervenduto!)", "-1.5..-0.5 (Sotto VWAP)", "-0.5..+0.5 (Intorno VWAP)", "+0.5..+1.5 (Sopra VWAP)", ">+1.5 (Esteso su)"],
    )
    _print_buckets(tps, "vwap_bin", "3A. Posizione VWAP Z-Score all'ingresso (stiamo shortando i minimi?)")

    tps["er_bin"] = pd.cut(
        tps["er_1h"],
        bins=[0.0, 0.35, 0.45, 0.60, 1.1],
        labels=["0.25-0.35 (Debole)", "0.35-0.45 (Medio)", "0.45-0.60 (Forte)", ">0.60 (Estremo)"],
    )
    _print_buckets(tps, "er_bin", "3B. Forza Trend 1H (er_1h)")

    tps["fr_bin"] = pd.cut(
        tps["funding_zscore_30d"],
        bins=[-99.0, -1.0, 0.0, 1.0, 99.0],
        labels=["<-1.0 (Short affollati)", "-1.0..0.0", "0.0..+1.0", ">+1.0 (Long pagano)"],
    )
    _print_buckets(tps, "fr_bin", "3C. Funding Rate Z-Score 30d")

    tps["oi_bin"] = tps["oi_quadrant"]
    _print_buckets(tps, "oi_bin", "3D. Quadrante OI vs Prezzo")

    print("\n" + sep)


if __name__ == "__main__":
    main()