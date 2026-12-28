# backtest/check_v4_filter.py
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
        "n": len(r), "wr": float((r > 0).mean() * 100.0),
        "tot_r": tot_r, "avg_r": float(r.mean()), "pf": pf, "max_dd": max_dd, "ret_dd": ret_dd,
    }


def _cap2(df: pd.DataFrame) -> pd.DataFrame:
    ordered = df.sort_values("open_ts").reset_index(drop=True)
    active: list[tuple[pd.Timestamp, str]] = []
    keep: list[int] = []
    for idx, row in ordered.iterrows():
        now_ts = row["open_ts"]
        d = row["direction"]
        active = [(ct, dr) for ct, dr in active if ct > now_ts]
        if sum(1 for _, dr in active if dr == d) < 2:
            keep.append(idx)
            active.append((row["close_ts"], d))
    return ordered.iloc[keep].reset_index(drop=True)


def main() -> None:
    df = pd.read_csv(ML_DATASET_PATH)
    sel = df[df["was_selected"] == 1].copy()
    sel["open_ts"] = pd.to_datetime(sel["eval_time_utc"], utc=True)
    sel["close_ts"] = sel["open_ts"] + pd.to_timedelta(np.maximum(sel["bars_held"].astype(int), 1) * 15, unit="m")
    sel = sel.sort_values("open_ts").reset_index(drop=True)

    # Gate simmetrico v4 su TREND_PULLBACK:
    # LONG : oi_quadrant in {NEW_LONGS, NEUTRAL} e funding_zscore_30d <= +1.0
    # SHORT: oi_quadrant in {NEW_SHORTS, NEUTRAL} e funding_zscore_30d >= -1.0
    is_tpl = sel["strategy"] == "TREND_PULLBACK_LONG"
    is_tps = sel["strategy"] == "TREND_PULLBACK_SHORT"
    pass_tpl = sel["oi_quadrant"].isin(["NEW_LONGS", "NEUTRAL"]) & (sel["funding_zscore_30d"] <= 1.0)
    pass_tps = sel["oi_quadrant"].isin(["NEW_SHORTS", "NEUTRAL"]) & (sel["funding_zscore_30d"] >= -1.0)

    v4 = sel[(~is_tpl & ~is_tps) | (is_tpl & pass_tpl) | (is_tps & pass_tps)].copy()
    core = sel[~is_tps].copy()

    sep = "=" * 98
    print("\n" + sep)
    print(" TEST SIMMETRIA GATE v4 (OI Quadrant + Funding |Z|<=1.0 su TREND_PULLBACK) | 180 giorni")
    print(sep)
    print(f" {'Configurazione':<42} {'Trade':>6} {'WR %':>7} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8} {'R/DD':>6}")
    print(" " + "-" * 96)

    for label, sub_df in [
        ("v3 Base - TREND_PULLBACK_LONG", sel[is_tpl]),
        ("v4 Gate - TREND_PULLBACK_LONG", v4[v4["strategy"] == "TREND_PULLBACK_LONG"]),
        ("v3 Base - TREND_PULLBACK_SHORT", sel[is_tps]),
        ("v4 Gate - TREND_PULLBACK_SHORT", v4[v4["strategy"] == "TREND_PULLBACK_SHORT"]),
        ("v3 Portafoglio Completo (Max 2)", _cap2(sel)),
        ("v4 Portafoglio Completo (Max 2)", _cap2(v4)),
        ("Core senza TPS (Max 2)", _cap2(core)),
    ]:
        s = _stats(sub_df)
        print(
            f" {label:<42} {s['n']:>6} {s['wr']:>6.1f}% "
            f"{s['tot_r']:>+8.2f}R {s['avg_r']:>+8.3f}R {s['pf']:>6.2f} {-s['max_dd']:>7.2f}R {s['ret_dd']:>6.2f}"
        )

    print("-" * 98)
    print(" CURVA MENSILE v4 (Max 2 stessa dir.) vs CORE (Max 2 stessa dir.):")
    v4_c2 = _cap2(v4)
    core_c2 = _cap2(core)
    v4_c2["month"] = v4_c2["open_ts"].dt.tz_convert(None).dt.to_period("M").astype(str)
    core_c2["month"] = core_c2["open_ts"].dt.tz_convert(None).dt.to_period("M").astype(str)
    months = sorted(set(v4_c2["month"]).union(set(core_c2["month"])))
    print(f" {'Mese':<10} | {'v4 N':>5} {'v4 Tot R':>9} {'v4 PF':>6} | {'Core N':>6} {'Core R':>9} {'Core PF':>7}")
    print(" " + "-" * 66)
    for m in months:
        sv = _stats(v4_c2[v4_c2["month"] == m])
        sc = _stats(core_c2[core_c2["month"] == m])
        print(
            f" {m:<10} | {sv['n']:>5} {sv['tot_r']:>+8.2f}R {sv['pf']:>6.2f} | "
            f"{sc['n']:>6} {sc['tot_r']:>+8.2f}R {sc['pf']:>7.2f}"
        )
    print(sep)


if __name__ == "__main__":
    main()