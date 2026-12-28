# ml/diagnose_edge.py
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATASET_PATH = Path("data") / "ml_dataset.csv"


def _print_group_table(df: pd.DataFrame, group_col: str, title: str) -> None:
    print(f"\n {title}")
    print(f" {'Fascia / Categoria':<28} {'N':>6} {'WR %':>7} {'Avg R':>9} {'Tot R':>9} {'PF':>6} {'Avg RR':>7}")
    print(" " + "-" * 78)

    for key, grp in df.groupby(group_col, observed=False):
        n = len(grp)
        if n == 0:
            continue
        r = grp["realized_r"].to_numpy(dtype=float)
        wr = float((r > 0).mean() * 100.0)
        avg_r = float(r.mean())
        tot_r = float(r.sum())
        gw = float(r[r > 0].sum())
        gl = abs(float(r[r <= 0].sum()))
        pf = gw / gl if gl > 1e-12 else (99.0 if gw > 0 else 0.0)
        avg_rr = float(grp["rr_net"].mean())
        print(
            f" {str(key):<28} {n:>6} {wr:>6.1f}% {avg_r:>+8.3f}R {tot_r:>+8.2f}R {pf:>6.2f} {avg_rr:>7.2f}"
        )


def main() -> None:
    df = pd.read_csv(DATASET_PATH)
    df["eval_time_utc"] = pd.to_datetime(df["eval_time_utc"], utc=True)
    df = df.sort_values("eval_time_utc").reset_index(drop=True)

    # Analisi SOLO sul 70% Train per non contaminare il 30% Out-Of-Sample
    split_ts = df["eval_time_utc"].quantile(0.70)
    train = df[df["eval_time_utc"] <= split_ts].copy()

    train["family"] = (
        train["strategy"]
        .str.replace("_LONG", "", regex=False)
        .str.replace("_SHORT", "", regex=False)
    )
    train["sl_in_atr"] = train["sl_pct"] / train["atr_15m_pct"].replace(0.0, np.nan)
    dir_sign = np.where(train["direction"] == "LONG", 1.0, -1.0)
    train["room_to_target"] = np.where(dir_sign > 0, train["room_to_res_atr"], train["room_to_sup_atr"])
    train["aligned_mtf"] = train["mtf_alignment"] * dir_sign
    train["aligned_vwap_z"] = train["vwap_zscore"] * dir_sign

    sep = "=" * 84
    print(sep)
    print(f" RADIOGRAFIA EDGE (SOLO 70% TRAIN: {len(train)} campioni | fino a {split_ts.strftime('%Y-%m-%d')})")
    print(" Il 30% finale resta sigillato come Out-Of-Sample puro.")
    print(sep)

    _print_group_table(train, "strategy", "1. PER STRATEGIA COMPLETA")

    # Escludi Breakout per leggere pulite Mean Reversion + Trend Pullback
    core = train[train["family"] != "VOLATILITY_BREAKOUT"].copy()
    print(f"\n >>> Da qui in poi SOLO Mean Reversion + Trend Pullback ({len(core)} campioni, senza Breakout):")

    core["sl_atr_bin"] = pd.cut(
        core["sl_in_atr"], bins=[0.0, 1.15, 1.6, 2.2, 3.2, 99.0],
        labels=["<=1.15 ATR", "1.15-1.6 ATR", "1.6-2.2 ATR", "2.2-3.2 ATR", ">3.2 ATR"],
    )
    _print_group_table(core, "sl_atr_bin", "2. LARGHEZZA STOP LOSS (in multipli di ATR 15m)")

    core["vr_bin"] = pd.cut(
        core["vr_1h"], bins=[0.0, 0.75, 0.95, 1.15, 1.40, 99.0],
        labels=["<0.75 (Compresso)", "0.75-0.95", "0.95-1.15", "1.15-1.40", ">1.40 (Caos)"],
    )
    _print_group_table(core, "vr_bin", "3. VOLATILITY RATIO 1H (vr_1h)")

    core["room_bin"] = pd.cut(
        core["room_to_target"], bins=[-2.0, 0.0, 1.2, 2.5, 4.5, 99.0],
        labels=["Nessuno/NA", "0-1.2 ATR", "1.2-2.5 ATR", "2.5-4.5 ATR", ">4.5 ATR"],
    )
    _print_group_table(core, "room_bin", "4. SPAZIO VERSO TARGET (room_to_target_atr)")

    core["rr_bin"] = pd.cut(
        core["rr_net"], bins=[0.0, 1.5, 2.2, 3.2, 5.0, 99.0],
        labels=["1.15-1.5", "1.5-2.2", "2.2-3.2", "3.2-5.0", ">5.0"],
    )
    _print_group_table(core, "rr_bin", "5. RAPPORTO RISCHIO/RENDIMENTO NETTO (rr_net)")

    core["snr_bin"] = pd.cut(
        core["cycle_4h_snr"], bins=[-1.0, 0.4, 0.75, 1.1, 99.0],
        labels=["<0.40 (Rumore)", "0.40-0.75", "0.75-1.10", ">1.10 (Ciclo forte)"],
    )
    _print_group_table(core, "snr_bin", "6. FORZA CICLO DSP 4H (cycle_4h_snr)")

    core["mtf_bin"] = pd.cut(
        core["aligned_mtf"], bins=[-1.1, -0.3, 0.25, 0.65, 1.1],
        labels=["Contro (<-0.3)", "Neutro (-0.3..0.25)", "A favore (0.25..0.65)", "Forte (>0.65)"],
    )
    _print_group_table(core, "mtf_bin", "7. ALLINEAMENTO MTF NELLA DIREZIONE DEL TRADE")

    core["fit_bin"] = pd.cut(
        core["regime_fit"], bins=[0.0, 0.45, 0.55, 0.65, 0.80, 1.1],
        labels=["0.35-0.45", "0.45-0.55", "0.55-0.65", "0.65-0.80", ">0.80"],
    )
    _print_group_table(core, "fit_bin", "8. REGIME FIT ATTUALE")

    print("\n" + sep)


if __name__ == "__main__":
    main()
