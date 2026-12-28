# ml/train_meta_model.py
from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

DATASET_PATH = Path("data") / "ml_dataset.csv"
MODEL_OUT_PATH = Path("models") / "meta_lgbm.joblib"

STRATEGY_FAMILIES = ("MEAN_REVERSION", "TREND_PULLBACK")
REGIME_STATES = ("RANGING", "TRENDING_UP", "TRENDING_DOWN", "HIGH_VOL_CHAOS")
OI_QUADRANTS = ("NEW_LONGS", "SHORT_COVERING", "NEW_SHORTS", "LONG_LIQUIDATION", "NEUTRAL")


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature 100% pre-trade e simmetriche rispetto alla direzione (nessun is_long
    per evitare memorizzazione di bull/bear market del periodo di training).
    """
    out = pd.DataFrame(index=df.index)
    dir_sign = np.where(df["direction"] == "LONG", 1.0, -1.0)

    # Geometria del piano e punteggio base
    out["regime_fit"] = df["regime_fit"].astype(float)
    out["rr_net"] = df["rr_net"].astype(float)
    out["sl_pct"] = df["sl_pct"].astype(float)
    out["tp_pct"] = df["tp_pct"].astype(float)
    out["breakeven_wr"] = df["breakeven_wr"].astype(float)
    out["atr_15m_pct"] = df["atr_15m_pct"].astype(float)
    out["sl_in_atr"] = (
        (df["sl_pct"] / df["atr_15m_pct"].replace(0.0, np.nan))
        .fillna(1.6)
        .astype(float)
    )

    # Regime e volatilita
    out["er_1h"] = df["er_1h"].astype(float)
    out["vr_1h"] = df["vr_1h"].astype(float)

    # Feature direzionali allineate al verso del trade (+ = a favore, - = contro)
    out["aligned_mtf"] = df["mtf_alignment"].astype(float) * dir_sign
    out["aligned_vwap_z"] = df["vwap_zscore"].astype(float) * dir_sign
    out["aligned_funding_z"] = df["funding_zscore_30d"].astype(float) * dir_sign
    out["aligned_cvd_abs"] = df["cvd_absorption_15m"].astype(float) * dir_sign
    out["aligned_btc_15m"] = df["btc_15m_change_pct"].astype(float) * dir_sign
    out["oi_delta_1h_pct"] = df["oi_delta_1h_pct"].astype(float)

    # Spazio verso target e verso supporto dietro lo stop
    room_sup = df["room_to_sup_atr"].astype(float)
    room_res = df["room_to_res_atr"].astype(float)
    out["room_to_target_atr"] = np.where(dir_sign > 0, room_res, room_sup)
    out["room_to_stop_side_atr"] = np.where(dir_sign > 0, room_sup, room_res)

    # Cicli DSP (codifica circolare sin/cos + SNR)
    rad_4h = np.deg2rad(df["cycle_4h_phase_deg"].astype(float))
    rad_1h = np.deg2rad(df["cycle_1h_phase_deg"].astype(float))
    out["cyc4h_sin"] = np.sin(rad_4h) * dir_sign
    out["cyc4h_cos"] = np.cos(rad_4h) * dir_sign
    out["cyc4h_period"] = df["cycle_4h_period"].astype(float)
    out["cyc4h_snr"] = df["cycle_4h_snr"].astype(float)
    out["cyc4h_reliable"] = df["cycle_4h_reliable"].astype(float)

    out["cyc1h_sin"] = np.sin(rad_1h) * dir_sign
    out["cyc1h_cos"] = np.cos(rad_1h) * dir_sign
    out["cyc1h_snr"] = df["cycle_1h_snr"].astype(float)
    out["cyc1h_reliable"] = df["cycle_1h_reliable"].astype(float)

    # Stagionalita intraday (sessioni Asia / Londra / NY)
    hour_rad = 2.0 * np.pi * df["hour_utc"].astype(float) / 24.0
    out["hour_sin"] = np.sin(hour_rad)
    out["hour_cos"] = np.cos(hour_rad)
    out["is_weekend"] = (df["day_of_week"].astype(int) >= 5).astype(float)

    # One-hot su famiglia strategia, regime e quadrante OI (indipendente dal simbolo)
    strat_fam = (
        df["strategy"]
        .str.replace("_LONG", "", regex=False)
        .str.replace("_SHORT", "", regex=False)
    )
    for fam in STRATEGY_FAMILIES:
        out[f"fam_{fam}"] = (strat_fam == fam).astype(float)
    for reg in REGIME_STATES:
        out[f"reg_{reg}"] = (df["regime_state"] == reg).astype(float)
    for quad in OI_QUADRANTS:
        out[f"oi_{quad}"] = (df["oi_quadrant"] == quad).astype(float)

    return out


def _portfolio_stats(r_series: pd.Series) -> dict:
    if r_series.empty:
        return {"n": 0, "wr": 0.0, "tot_r": 0.0, "avg_r": 0.0, "pf": 0.0, "max_dd": 0.0}
    vals = r_series.to_numpy(dtype=float)
    wins = vals[vals > 0]
    losses = vals[vals <= 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = abs(float(losses.sum())) if len(losses) else 0.0
    pf = gw / gl if gl > 1e-12 else (99.0 if gw > 0 else 0.0)
    eq = np.cumsum(vals)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float((peaks - eq).max()) if len(eq) else 0.0
    return {
        "n": len(vals),
        "wr": float((vals > 0).mean() * 100.0),
        "tot_r": float(vals.sum()),
        "avg_r": float(vals.mean()),
        "pf": pf,
        "max_dd": max_dd,
    }


def train_and_evaluate(
    dataset_path: Path,
    train_ratio: float = 0.70,
    min_ai_ev_r: float = 0.05,
) -> None:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset non trovato: {dataset_path}. Esegui prima run_backtest.py."
        )

    df = pd.read_csv(dataset_path)
    df["eval_time_utc"] = pd.to_datetime(df["eval_time_utc"], utc=True)
    df = df.sort_values("eval_time_utc").reset_index(drop=True)

    if len(df) < 150:
        print(
            f"[ATTENZIONE] Dataset molto piccolo ({len(df)} righe). Consigliate almeno 1000+ righe multi-coin."
        )

    # Split rigorosamente cronologico (nessuna mescolanza temporale)
    split_ts = df["eval_time_utc"].quantile(train_ratio)
    train_df = df[df["eval_time_utc"] <= split_ts].reset_index(drop=True)
    test_df = df[df["eval_time_utc"] > split_ts].reset_index(drop=True)

    X_train = extract_features(train_df)
    y_train = train_df["label"].astype(int).to_numpy()
    X_test = extract_features(test_df)
    y_test = test_df["label"].astype(int).to_numpy()

    # LightGBM fortemente regolarizzato (alberi bassi) per ridurre overfitting su dati finanziari
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=180,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    p_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, p_test) if len(np.unique(y_test)) > 1 else 0.5
    brier = brier_score_loss(y_test, p_test)
    ll = log_loss(y_test, p_test, labels=[0, 1])
    base_brier = brier_score_loss(
        y_test, np.full_like(p_test, y_train.mean(), dtype=float)
    )

    # Calcolo EV_R previsto dall'AI sul test out-of-sample
    test_eval = test_df.copy()
    test_eval["p_ai"] = p_test
    test_eval["ai_ev_r"] = test_eval["p_ai"] * (1.0 + test_eval["rr_net"]) - 1.0

    # Confronto sui trade SELECTED out-of-sample (prima vs dopo filtro AI)
    sel_oos = test_eval[test_eval["was_selected"] == 1]
    sel_ai = sel_oos[sel_oos["ai_ev_r"] >= min_ai_ev_r]

    # Confronto anche su TUTTI i candidati (inclusi i quasi-qualificati promossi dall'AI)
    all_ai_high = test_eval[test_eval["ai_ev_r"] >= 0.15]

    sep = "=" * 96
    sub = "-" * 96
    print("\n" + sep)
    print(" AI META-LABELING (LightGBM) | VALIDAZIONE RIGOROSA OUT-OF-SAMPLE")
    print(sep)
    print(
        f" Train : {len(train_df)} campioni ({train_df['eval_time_utc'].min().strftime('%Y-%m-%d')} -> "
        f"{split_ts.strftime('%Y-%m-%d')}) | WR base: {y_train.mean()*100:.1f}%"
    )
    print(
        f" Test  : {len(test_df)} campioni ({split_ts.strftime('%Y-%m-%d')} -> "
        f"{test_df['eval_time_utc'].max().strftime('%Y-%m-%d')}) | WR base: {y_test.mean()*100:.1f}%"
    )
    print(
        f" Metriche OOS -> ROC-AUC: {auc:.3f} | LogLoss: {ll:.3f} | "
        f"Brier: {brier:.4f} (Baseline: {base_brier:.4f})"
    )
    print(sub)

    print(" IMPATTO OUT-OF-SAMPLE (solo date future mai viste dal modello):")
    print(
        f" {'Configurazione OOS':<46} {'Trade':>6} {'WR Reale':>9} {'Tot (R)':>9} {'Avg (R)':>9} {'PF':>6} {'MaxDD':>8}"
    )
    print(" " + "-" * 96)
    for label, sub_df in [
        ("1. Regole Base (SELECTED senza AI)", sel_oos),
        (f"2. Regole Base + Filtro AI (EV_R >= {min_ai_ev_r:+.2f}R)", sel_ai),
        ("3. Tutti i setup filtrati AI (EV_R >= +0.15R)", all_ai_high),
    ]:
        st = _portfolio_stats(sub_df["realized_r"])
        print(
            f" {label:<46} {st['n']:>6} {st['wr']:>8.1f}% "
            f"{st['tot_r']:>+8.2f}R {st['avg_r']:>+8.3f}R {st['pf']:>6.2f} {-st['max_dd']:>7.2f}R"
        )

    print(sub)
    imp = pd.Series(
        model.booster_.feature_importance(importance_type="gain"),
        index=X_train.columns,
    )
    imp = imp.sort_values(ascending=False).head(12)
    print(" TOP 12 FEATURE PIU PREDITTIVE (LightGBM Gain):")
    for feat, score in imp.items():
        print(f"  - {feat:<26}: {score:>8.1f}")
    print(sep)

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X_train.columns),
            "train_end_utc": split_ts.isoformat(),
            "oos_auc": round(float(auc), 4),
            "oos_brier": round(float(brier), 4),
        },
        MODEL_OUT_PATH,
    )
    print(f" Modello salvato in: {MODEL_OUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Addestra e valida il modello LightGBM di Meta-Labeling"
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--min-ev-r", type=float, default=0.05)
    args = parser.parse_args()

    train_and_evaluate(
        args.dataset,
        train_ratio=args.train_ratio,
        min_ai_ev_r=args.min_ev_r,
    )