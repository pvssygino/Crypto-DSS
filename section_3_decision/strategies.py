# section_3_decision/strategies.py
from __future__ import annotations

from typing import Literal
from schemas.state import (
    MetaState,
    PendingLimitSetup,
    PriceZone,
    Section1Context,
    Section2Technical,
    Section3Decision,
    StrategyEvaluation,
)
from section_3_decision.ev_engine import build_trade_plan


def _sorted_zones(sec2: Section2Technical) -> tuple[list[PriceZone], list[PriceZone]]:
    supports = sorted([z for z in sec2.zones if z.type == "SUPPORT"], key=lambda z: z.price_mid, reverse=True)
    resistances = sorted([z for z in sec2.zones if z.type == "RESISTANCE"], key=lambda z: z.price_mid)
    return supports, resistances


def _first_defended(zones: list[PriceZone], min_strength: float = 0.45) -> PriceZone | None:
    for z in zones:
        if not z.is_sweep_target and z.strength >= min_strength:
            return z
    return zones[0] if zones else None


def _apply_sl_floor(
    direction: Literal["LONG", "SHORT"],
    entry: float,
    structural_sl: float,
    atr_15m: float,
    min_atr_mult: float = 1.6,
) -> float:
    """Garantisce uno Stop-Loss minimo pari a min_atr_mult * ATR_15m (sweet spot 1.6-2.2 ATR)."""
    min_dist = min_atr_mult * atr_15m
    if direction == "LONG":
        return min(structural_sl, entry - min_dist)
    return max(structural_sl, entry + min_dist)


def _cap_tp_before_obstacle(
    direction: Literal["LONG", "SHORT"],
    entry: float,
    tp: float | None,
    opp_zones: list[PriceZone],
) -> float | None:
    """Ferma il Take-Profit davanti a qualsiasi zona difesa forte (>=0.55) o con OB_WALL."""
    if tp is None:
        return None
    for z in opp_zones:
        is_obstacle = (not z.is_sweep_target) and (z.strength >= 0.55 or "OB_WALL" in z.sources)
        if not is_obstacle:
            continue
        if direction == "LONG" and entry < z.price_low < tp:
            return z.price_low
        if direction == "SHORT" and tp < z.price_high < entry:
            return z.price_high
    return tp


def _next_target(
    zones: list[PriceZone],
    entry: float,
    direction: Literal["LONG", "SHORT"],
    min_dist: float,
) -> float | None:
    for z in zones:
        if direction == "LONG" and (z.price_mid - entry) >= min_dist:
            return z.price_low if not z.is_sweep_target else z.price_mid
        if direction == "SHORT" and (entry - z.price_mid) >= min_dist:
            return z.price_high if not z.is_sweep_target else z.price_mid
    return None


def _evaluate_mean_reversion(
    direction: Literal["LONG", "SHORT"],
    meta: MetaState,
    sec1: Section1Context,
    sec2: Section2Technical,
    supports: list[PriceZone],
    resistances: list[PriceZone],
) -> StrategyEvaluation:
    name = f"MEAN_REVERSION_{direction}"
    pros: list[str] = []
    cons: list[str] = []
    veto = False

    dir_sign = 1 if direction == "LONG" else -1
    er = sec1.regime.efficiency_ratio_1h
    vr = sec1.regime.volatility_ratio
    mtf = sec2.mtf_alignment
    macro_coin = sec2.macro_bias_4h
    macro_btc = sec2.btc_macro_bias_4h
    z_vwap = sec2.vwap_zscore
    z_fr = sec1.derivatives_flow.funding_zscore_30d
    abs_cvd = sec1.derivatives_flow.cvd_absorption_15m
    cyc = sec1.cycle_4h

    # --- Hard Gates (simmetrici Long/Short + Macro Filter 4H EMA200) ---
    if sec1.regime.state == "HIGH_VOL_CHAOS" or vr > 1.55:
        veto = True
        cons.append(f"Regime HIGH_VOL_CHAOS (VR={vr} > 1.55): alto rischio rotture violente")
    if vr < 0.85:
        veto = True
        cons.append(f"Volatilita troppo compressa (VR={vr} < 0.85): alta probabilita di espansione contro il range")
    if er > 0.35:
        veto = True
        cons.append(f"ER={er} > 0.35 (mercato direzionale, non laterale)")
    if cyc.cycle_snr >= 0.90:
        veto = True
        cons.append(f"Onda ciclica 4H troppo ampia (SNR={cyc.cycle_snr} >= 0.90): alto rischio sfondamento su 15m")

    if macro_coin == -dir_sign and macro_btc == -dir_sign:
        veto = True
        cons.append(
            f"Macro-trend 4H EMA200 contrario su coin ({macro_coin:+d}) e BTC ({macro_btc:+d}): "
            f"vietato Mean Reversion {direction} contro macro-trend pieno"
        )

    if direction == "LONG":
        if mtf <= -0.60:
            veto = True
            cons.append(f"Contro-trend HTF: MTF_ALIGN={mtf} ribassista su 4H+1H")
        if z_fr > 2.2:
            veto = True
            cons.append(f"Funding affollato sui Long (Z_FR={z_fr} > 2.2): rischio long squeeze")
        anchor = supports[0] if supports else None
        if anchor and anchor.is_sweep_target:
            veto = True
            cons.append(f"Supporto piu vicino ({anchor.price_mid}) e un magnete Sweep Target non difeso")
    else:
        if mtf >= 0.60:
            veto = True
            cons.append(f"Contro-trend HTF: MTF_ALIGN={mtf} rialzista su 4H+1H")
        if z_fr < -2.2:
            veto = True
            cons.append(f"Funding affollato sugli Short (Z_FR={z_fr} < -2.2): rischio short squeeze")
        anchor = resistances[0] if resistances else None
        if anchor and anchor.is_sweep_target:
            veto = True
            cons.append(f"Resistenza piu vicina ({anchor.price_mid}) e un magnete Sweep Target non difeso")

    # --- Regime & Context Fit Score ---
    fit = 0.0
    if er <= 0.25:
        fit += 0.25
        pros.append(f"Regime RANGING pulito (ER={er} <= 0.25)")
    elif er <= 0.35:
        fit += 0.15
        pros.append(f"Mercato moderatamente laterale (ER={er})")

    if 0.95 <= vr <= 1.25:
        fit += 0.20
        pros.append(f"Volatilita attiva ideale per mean reversion (VR={vr})")
    elif vr >= 0.85:
        fit += 0.10

    req_stretch = 2.2 if macro_coin == -dir_sign else 1.2
    stretch = -z_vwap if direction == "LONG" else z_vwap
    if stretch >= max(1.8, req_stretch):
        fit += 0.25
        pros.append(f"Forte estensione dal VWAP (Z_VWAP={z_vwap})")
    elif stretch >= req_stretch:
        fit += 0.15
        pros.append(f"Estensione moderata dal VWAP (Z_VWAP={z_vwap})")
    else:
        cons.append(f"Prezzo non abbastanza esteso dal VWAP (Z_VWAP={z_vwap}, richiesto almeno +/-{req_stretch})")

    if macro_coin == dir_sign:
        fit += 0.05
        pros.append(f"Macro 4H EMA200 favorevole ({macro_coin:+d})")

    if anchor:
        dist_atr = abs(meta.price - anchor.price_mid) / meta.atr_15m if meta.atr_15m > 0 else 99.0
        if dist_atr <= 0.9 and anchor.strength >= 0.55:
            fit += 0.20
            pros.append(f"Vicino a zona forte {anchor.price_mid} ({dist_atr:.2f} ATR, forza {anchor.strength})")
        elif dist_atr <= 1.3 and anchor.strength >= 0.45:
            fit += 0.10
        elif dist_atr > 1.3:
            cons.append(f"Prezzo ancora lontano dalla zona di rimbalzo {anchor.price_mid} ({dist_atr:.2f} ATR)")

    if (direction == "LONG" and abs_cvd > 0.15) or (direction == "SHORT" and abs_cvd < -0.15):
        fit += 0.10
        pros.append(f"Assorbimento CVD favorevole ({abs_cvd})")

    if cyc.cycle_snr < 0.45:
        fit += 0.10
        pros.append(f"Assenza di macro-onda 4H ostile (SNR={cyc.cycle_snr} < 0.45)")
    elif cyc.cycle_snr >= 0.70:
        fit = max(fit - 0.10, 0.0)
        cons.append(f"Onda ciclica 4H elevata (SNR={cyc.cycle_snr}): cautela su 15m")

    fit = round(min(max(fit, 0.0), 1.0), 3)

    # --- Piano Strutturale (SL >= 1.6 ATR_15m + Cap davanti a ostacoli) ---
    plan = None
    if anchor:
        entry = meta.price
        if direction == "LONG":
            sl = _apply_sl_floor("LONG", entry, anchor.price_low - 0.45 * meta.atr_15m, meta.atr_15m)
            tp_cand = sec2.vwap_daily if sec2.vwap_daily > entry + 1.2 * meta.atr_15m else _next_target(resistances, entry, "LONG", 1.2 * meta.atr_15m)
            tp_cand = _cap_tp_before_obstacle("LONG", entry, tp_cand, resistances)
        else:
            sl = _apply_sl_floor("SHORT", entry, anchor.price_high + 0.45 * meta.atr_15m, meta.atr_15m)
            tp_cand = sec2.vwap_daily if sec2.vwap_daily < entry - 1.2 * meta.atr_15m else _next_target(supports, entry, "SHORT", 1.2 * meta.atr_15m)
            tp_cand = _cap_tp_before_obstacle("SHORT", entry, tp_cand, supports)

        if tp_cand is not None:
            plan = build_trade_plan(direction, "LIMIT_POST_ONLY", entry, sl, tp_cand, fit, "MEAN_REVERSION")

    if veto:
        return StrategyEvaluation(
            strategy=name, direction=direction, status="VETO", regime_fit=fit,
            trade_plan=plan, reasons_pro=pros, reasons_con=cons,
        )

    min_rr = 1.50
    min_ev_pct = 0.08
    min_ev_r = 0.08
    qualified = (
        plan is not None
        and fit >= 0.50
        and stretch >= req_stretch
        and plan.rr_net >= min_rr
        and plan.expected_value_pct >= min_ev_pct
        and plan.expected_value_r >= min_ev_r
    )
    if plan is None:
        cons.append("Impossibile costruire un piano SL/TP coerente con le zone attuali")
    else:
        if plan.rr_net < min_rr:
            cons.append(f"R:R netto troppo basso ({plan.rr_net} < {min_rr})")
        if plan.expected_value_pct < min_ev_pct or plan.expected_value_r < min_ev_r:
            cons.append(f"Valore atteso insufficiente (EV={plan.expected_value_pct}% / {plan.expected_value_r:+.3f}R)")
    if fit < 0.50:
        cons.append(f"Fit di contesto insufficiente ({fit} < 0.50)")

    return StrategyEvaluation(
        strategy=name,
        direction=direction,
        status="CANDIDATE" if qualified else "REJECTED",
        regime_fit=fit,
        trade_plan=plan,
        reasons_pro=pros,
        reasons_con=cons,
    )


def _evaluate_trend_pullback(
    direction: Literal["LONG", "SHORT"],
    meta: MetaState,
    sec1: Section1Context,
    sec2: Section2Technical,
    supports: list[PriceZone],
    resistances: list[PriceZone],
) -> StrategyEvaluation:
    name = f"TREND_PULLBACK_{direction}"
    pros: list[str] = []
    cons: list[str] = []
    veto = False

    er = sec1.regime.efficiency_ratio_1h
    vr = sec1.regime.volatility_ratio
    mtf = sec2.mtf_alignment
    macro_coin = sec2.macro_bias_4h
    macro_btc = sec2.btc_macro_bias_4h
    z_fr = sec1.derivatives_flow.funding_zscore_30d
    oi_quad = sec1.derivatives_flow.oi_price_quadrant
    cyc = sec1.cycle_4h

    dir_sign = 1 if direction == "LONG" else -1
    aligned_mtf = mtf * dir_sign
    allowed_oi = ("NEW_LONGS", "NEUTRAL") if direction == "LONG" else ("NEW_SHORTS", "NEUTRAL")

    # --- Hard Gates v4 (simmetrici: Macro 4H + OI confermativo + Funding |Z| <= 1.0) ---
    if macro_coin != dir_sign:
        veto = True
        cons.append(
            f"Macro 4H EMA200 non concorde per {direction} (coin_macro={macro_coin:+d}): "
            f"vietato pullback contro-macro o in transizione"
        )
    if macro_btc == -dir_sign:
        veto = True
        cons.append(
            f"BTC in macro-trend contrario su 4H EMA200 (btc_macro={macro_btc:+d}): "
            f"vietato pullback {direction} contro BTC"
        )
    if sec1.regime.state == "HIGH_VOL_CHAOS":
        veto = True
        cons.append("Regime HIGH_VOL_CHAOS: stop-hunt ad alto rischio sui pullback")
    if vr < 0.85:
        veto = True
        cons.append(f"Volatilita compressa (VR={vr} < 0.85): manca spinta direzionale")
    if aligned_mtf < 0.70:
        veto = True
        cons.append(f"Allineamento MTF insufficiente ({mtf:+.2f}): richiesti 4H+1H concordi e 15m stabilizzato (>=0.70)")
    if er < 0.25:
        veto = True
        cons.append(f"Regime laterale (ER={er} < 0.25): manca un trend consolidato su 1H")
    if cyc.cycle_snr >= 0.90:
        veto = True
        cons.append(f"Onda ciclica 4H troppo ampia (SNR={cyc.cycle_snr} >= 0.90): alto rischio inversione su 15m")
    if oi_quad not in allowed_oi:
        veto = True
        cons.append(
            f"Flusso OI non confermativo per pullback {direction} ({oi_quad}): "
            f"richiesti {allowed_oi[0]} o NEUTRAL (evita esaurimento/contro-leva)"
        )
    if direction == "LONG" and z_fr > 1.0:
        veto = True
        cons.append(f"Funding affollato sui Long (Z_FR={z_fr} > 1.0): alto rischio long squeeze")
    if direction == "SHORT" and z_fr < -1.0:
        veto = True
        cons.append(f"Funding affollato sugli Short (Z_FR={z_fr} < -1.0): alto rischio short squeeze")

    # --- Fit Score ---
    fit = 0.0
    if macro_coin == dir_sign:
        pros.append(f"Macro 4H EMA200 allineato ({macro_coin:+d}, BTC={macro_btc:+d})")

    if aligned_mtf >= 0.95:
        fit += 0.30
        pros.append(f"Allineamento completo 4H+1H+15m ({sec2.timeframe_biases}, MTF={mtf:+.2f})")
    elif aligned_mtf >= 0.70:
        fit += 0.20
        pros.append(f"Trend 4H+1H concorde con 15m stabilizzato ({sec2.timeframe_biases}, MTF={mtf:+.2f})")

    if er >= 0.35:
        fit += 0.15
        pros.append(f"Trend attivo su 1H (ER={er})")
    elif er >= 0.25:
        fit += 0.10

    if 0.95 <= vr <= 1.30:
        fit += 0.20
        pros.append(f"Volatilita attiva favorevole alla continuazione (VR={vr})")
    elif vr >= 0.85:
        fit += 0.10

    anchor = _first_defended(supports if direction == "LONG" else resistances, min_strength=0.45)
    dist_atr = abs(meta.price - anchor.price_mid) / meta.atr_15m if (anchor and meta.atr_15m > 0) else 99.0
    if anchor and dist_atr <= 1.0:
        fit += 0.20
        pros.append(f"Prezzo a ridosso della zona di supporto/resistenza {anchor.price_mid} ({dist_atr:.2f} ATR)")
    elif anchor and dist_atr <= 1.5:
        fit += 0.10
    elif anchor:
        cons.append(f"Prezzo lontano dalla zona di appoggio {anchor.price_mid} ({dist_atr:.2f} ATR)")

    if (direction == "LONG" and oi_quad == "NEW_LONGS") or (direction == "SHORT" and oi_quad == "NEW_SHORTS"):
        fit += 0.10
        pros.append(f"Order flow derivati conferma il trend ({oi_quad})")

    if cyc.cycle_snr < 0.45:
        fit += 0.10
        pros.append(f"Struttura pulita senza macro-onda 4H ostile (SNR={cyc.cycle_snr} < 0.45)")
    elif cyc.cycle_snr >= 0.70:
        fit = max(fit - 0.10, 0.0)
        cons.append(f"Onda ciclica 4H elevata (SNR={cyc.cycle_snr})")

    fit = round(min(max(fit, 0.0), 1.0), 3)

    # --- Piano Strutturale (SL >= 1.6 ATR_15m) ---
    plan = None
    if anchor:
        entry = meta.price
        if direction == "LONG":
            sl = _apply_sl_floor("LONG", entry, anchor.price_low - 0.5 * meta.atr_15m, meta.atr_15m)
            tp_cand = _next_target(resistances, entry, "LONG", 1.8 * meta.atr_15m)
            tp_cand = _cap_tp_before_obstacle("LONG", entry, tp_cand, resistances)
        else:
            sl = _apply_sl_floor("SHORT", entry, anchor.price_high + 0.5 * meta.atr_15m, meta.atr_15m)
            tp_cand = _next_target(supports, entry, "SHORT", 1.8 * meta.atr_15m)
            tp_cand = _cap_tp_before_obstacle("SHORT", entry, tp_cand, supports)

        if tp_cand is not None:
            plan = build_trade_plan(direction, "LIMIT_POST_ONLY", entry, sl, tp_cand, fit, "TREND_PULLBACK")

    if veto:
        return StrategyEvaluation(
            strategy=name, direction=direction, status="VETO", regime_fit=fit,
            trade_plan=plan, reasons_pro=pros, reasons_con=cons,
        )

    min_rr = 1.60
    min_ev_pct = 0.08
    min_ev_r = 0.08
    qualified = (
        plan is not None
        and fit >= 0.50
        and dist_atr <= 1.4
        and plan.rr_net >= min_rr
        and plan.expected_value_pct >= min_ev_pct
        and plan.expected_value_r >= min_ev_r
    )
    if plan is None:
        cons.append("Nessun piano SL/TP valido sulle zone attuali")
    else:
        if plan.rr_net < min_rr:
            cons.append(f"R:R netto insufficiente ({plan.rr_net} < {min_rr})")
        if plan.expected_value_pct < min_ev_pct or plan.expected_value_r < min_ev_r:
            cons.append(f"Valore atteso insufficiente (EV={plan.expected_value_pct}% / {plan.expected_value_r:+.3f}R)")
    if fit < 0.50:
        cons.append(f"Fit di contesto insufficiente ({fit} < 0.50)")

    return StrategyEvaluation(
        strategy=name,
        direction=direction,
        status="CANDIDATE" if qualified else "REJECTED",
        regime_fit=fit,
        trade_plan=plan,
        reasons_pro=pros,
        reasons_con=cons,
    )


def _evaluate_volatility_breakout(
    direction: Literal["LONG", "SHORT"],
    meta: MetaState,
    sec1: Section1Context,
    sec2: Section2Technical,
    supports: list[PriceZone],
    resistances: list[PriceZone],
) -> StrategyEvaluation:
    """Sospesa: i breakout Taker su 15m hanno mostrato EV fortemente negativo nel backtest."""
    return StrategyEvaluation(
        strategy=f"VOLATILITY_BREAKOUT_{direction}",
        direction=direction,
        status="VETO",
        regime_fit=0.0,
        trade_plan=None,
        reasons_pro=[],
        reasons_con=[
            "Disattivata in v2/v4: i breakout Taker su 15m hanno EV negativo per fakeout (previsto futuro modulo Break & Retest)."
        ],
    )


def _build_pending_limit_plans(
    meta: MetaState,
    sec1: Section1Context,
    sec2: Section2Technical,
    supports: list[PriceZone],
    resistances: list[PriceZone],
    selected_strategy: str,
) -> list[PendingLimitSetup]:
    """
    Calcola zone di monitoraggio/alert sui livelli difesi vicini (0.4 - 6.5 ATR),
    coerenti con i filtri v4. Da usare come livelli di pre-allerta, non ordini ciechi.
    """
    if sec1.news_risk.veto or (sec1.btc_veto and meta.symbol != "BTCUSDT"):
        return []
    if sec1.regime.state == "HIGH_VOL_CHAOS" or sec1.regime.volatility_ratio > 1.55 or sec1.regime.volatility_ratio < 0.85:
        return []
    if sec1.cycle_4h.cycle_snr >= 0.90:
        return []
    if meta.atr_15m <= 1e-12:
        return []

    er = sec1.regime.efficiency_ratio_1h
    vr = sec1.regime.volatility_ratio
    mtf = sec2.mtf_alignment
    macro_coin = sec2.macro_bias_4h
    macro_btc = sec2.btc_macro_bias_4h
    z_fr = sec1.derivatives_flow.funding_zscore_30d
    oi_quad = sec1.derivatives_flow.oi_price_quadrant
    cyc = sec1.cycle_4h
    pending: list[PendingLimitSetup] = []

    def _valid_zone_distance(zone: PriceZone) -> tuple[bool, float, float]:
        dist_atr = abs(meta.price - zone.price_mid) / meta.atr_15m
        dist_pct = abs(meta.price - zone.price_mid) / meta.price * 100.0
        ok = (0.40 <= dist_atr <= 6.5) and (0.20 <= dist_pct <= 5.0)
        return ok, round(dist_atr, 2), round(dist_pct, 2)

    # 1. Zone di monitoraggio MEAN REVERSION
    if er <= 0.35:
        for direction, dir_sign, zone_pool, opp_pool in [
            ("LONG", 1, supports, resistances),
            ("SHORT", -1, resistances, supports),
        ]:
            strat_name = f"MEAN_REVERSION_{direction}"
            if strat_name == selected_strategy:
                continue
            if macro_coin == -dir_sign and macro_btc == -dir_sign:
                continue
            if direction == "LONG" and (mtf <= -0.60 or z_fr > 2.2):
                continue
            if direction == "SHORT" and (mtf >= 0.60 or z_fr < -2.2):
                continue

            target_zone = None
            for z in zone_pool:
                if z.is_sweep_target or z.strength < 0.55:
                    continue
                ok, _, _ = _valid_zone_distance(z)
                if ok:
                    target_zone = z
                    break
            if target_zone is None:
                continue

            _, dist_atr, dist_pct = _valid_zone_distance(target_zone)
            entry = target_zone.price_mid
            proj_z = (
                round((entry - sec2.vwap_daily) / sec2.vwap_std, 2)
                if sec2.vwap_std > 1e-12
                else 0.0
            )
            req_stretch = 2.2 if macro_coin == -dir_sign else 1.2
            proj_stretch = -proj_z if direction == "LONG" else proj_z
            if proj_stretch < req_stretch:
                continue

            if direction == "LONG":
                sl = _apply_sl_floor("LONG", entry, target_zone.price_low - 0.45 * meta.atr_15m, meta.atr_15m)
                tp = sec2.vwap_daily if sec2.vwap_daily > entry + 1.2 * meta.atr_15m else _next_target(opp_pool, entry, "LONG", 1.2 * meta.atr_15m)
                tp = _cap_tp_before_obstacle("LONG", entry, tp, opp_pool)
            else:
                sl = _apply_sl_floor("SHORT", entry, target_zone.price_high + 0.45 * meta.atr_15m, meta.atr_15m)
                tp = sec2.vwap_daily if sec2.vwap_daily < entry - 1.2 * meta.atr_15m else _next_target(opp_pool, entry, "SHORT", 1.2 * meta.atr_15m)
                tp = _cap_tp_before_obstacle("SHORT", entry, tp, opp_pool)

            if tp is None:
                continue

            p_fit = (0.25 if er <= 0.25 else 0.15) + (0.20 if 0.95 <= vr <= 1.25 else 0.10)
            p_fit += 0.25 if proj_stretch >= max(1.8, req_stretch) else 0.15
            p_fit += 0.20 if target_zone.strength >= 0.75 else 0.12
            if macro_coin == dir_sign:
                p_fit += 0.05
            if cyc.cycle_snr < 0.45:
                p_fit += 0.10
            p_fit = min(p_fit, 0.95)

            plan = build_trade_plan(direction, "LIMIT_POST_ONLY", entry, sl, tp, p_fit, "MEAN_REVERSION")
            if plan and plan.rr_net >= 1.50 and plan.expected_value_pct >= 0.10 and plan.expected_value_r >= 0.10:
                rationale = (
                    f"Zona alert difesa {target_zone.price_low}-{target_zone.price_high} "
                    f"(forza {target_zone.strength}, {', '.join(target_zone.sources)}); "
                    f"al tocco Z_VWAP proiettato={proj_z:+.2f}, VR={vr}, Macro={macro_coin:+d}/{macro_btc:+d}, target a {plan.take_profit}."
                )
                pending.append(
                    PendingLimitSetup(
                        strategy=strat_name,
                        direction=direction,
                        distance_pct=dist_pct,
                        distance_atr=dist_atr,
                        zone_strength=target_zone.strength,
                        regime_fit=round(p_fit, 3),
                        zone_sources=target_zone.sources,
                        projected_vwap_zscore=proj_z,
                        trade_plan=plan,
                        rationale=rationale,
                    )
                )

    # 2. Zone di monitoraggio TREND PULLBACK (coerenti con Gate v4: OI + Funding |Z| <= 1.0)
    if er >= 0.25:
        for direction, dir_sign, zone_pool, opp_pool in [
            ("LONG", 1, supports, resistances),
            ("SHORT", -1, resistances, supports),
        ]:
            strat_name = f"TREND_PULLBACK_{direction}"
            if strat_name == selected_strategy:
                continue
            if macro_coin != dir_sign or macro_btc == -dir_sign:
                continue
            aligned_mtf = mtf * dir_sign
            if aligned_mtf < 0.70:
                continue
            allowed_oi = ("NEW_LONGS", "NEUTRAL") if direction == "LONG" else ("NEW_SHORTS", "NEUTRAL")
            if oi_quad not in allowed_oi:
                continue
            if (direction == "LONG" and z_fr > 1.0) or (direction == "SHORT" and z_fr < -1.0):
                continue

            target_zone = None
            for z in zone_pool:
                if z.is_sweep_target or z.strength < 0.50:
                    continue
                ok, _, _ = _valid_zone_distance(z)
                if ok:
                    target_zone = z
                    break
            if target_zone is None:
                continue

            _, dist_atr, dist_pct = _valid_zone_distance(target_zone)
            entry = target_zone.price_mid
            if direction == "LONG":
                sl = _apply_sl_floor("LONG", entry, target_zone.price_low - 0.5 * meta.atr_15m, meta.atr_15m)
                tp = _next_target(opp_pool, entry, "LONG", 1.8 * meta.atr_15m)
                tp = _cap_tp_before_obstacle("LONG", entry, tp, opp_pool)
            else:
                sl = _apply_sl_floor("SHORT", entry, target_zone.price_high + 0.5 * meta.atr_15m, meta.atr_15m)
                tp = _next_target(opp_pool, entry, "SHORT", 1.8 * meta.atr_15m)
                tp = _cap_tp_before_obstacle("SHORT", entry, tp, opp_pool)

            if tp is None:
                continue

            p_fit = (0.30 if aligned_mtf >= 0.95 else 0.20) + (0.15 if er >= 0.35 else 0.10)
            p_fit += (0.20 if 0.95 <= vr <= 1.30 else 0.10) + 0.20
            if cyc.cycle_snr < 0.45:
                p_fit += 0.10
            p_fit = min(p_fit, 0.95)

            plan = build_trade_plan(direction, "LIMIT_POST_ONLY", entry, sl, tp, p_fit, "TREND_PULLBACK")
            if plan and plan.rr_net >= 1.60 and plan.expected_value_pct >= 0.10 and plan.expected_value_r >= 0.10:
                rationale = (
                    f"Pullback alert nel macro-trend 4H ({macro_coin:+d}, BTC={macro_btc:+d}) MTF={mtf:+.2f}, OI={oi_quad} "
                    f"su zona difesa {target_zone.price_low}-{target_zone.price_high} ({', '.join(target_zone.sources)}), "
                    f"target su {plan.take_profit}."
                )
                pending.append(
                    PendingLimitSetup(
                        strategy=strat_name,
                        direction=direction,
                        distance_pct=dist_pct,
                        distance_atr=dist_atr,
                        zone_strength=target_zone.strength,
                        regime_fit=round(p_fit, 3),
                        zone_sources=target_zone.sources,
                        projected_vwap_zscore=None,
                        trade_plan=plan,
                        rationale=rationale,
                    )
                )

    pending.sort(key=lambda x: x.trade_plan.expected_value_r, reverse=True)
    return pending[:2]


def _build_watch_levels(
    meta: MetaState,
    sec2: Section2Technical,
    supports: list[PriceZone],
    resistances: list[PriceZone],
) -> list[str]:
    levels: list[str] = []
    def_sup = _first_defended(supports, min_strength=0.60)
    def_res = _first_defended(resistances, min_strength=0.60)
    sweep_res = next((z for z in resistances if z.is_sweep_target), None)
    sweep_sup = next((z for z in supports if z.is_sweep_target), None)

    if def_sup:
        levels.append(
            f"Supporto chiave {def_sup.price_low}-{def_sup.price_high} (forza {def_sup.strength}, {', '.join(def_sup.sources)}): attendi retest con assorbimento CVD per Long."
        )
    if def_res:
        levels.append(
            f"Resistenza chiave {def_res.price_low}-{def_res.price_high} (forza {def_res.strength}, {', '.join(def_res.sources)}): zona di rigetto per Mean Reversion Short o target Long."
        )
    if sweep_res:
        levels.append(
            f"Magnete stop sopra a {sweep_res.price_mid} ({sweep_res.touches} tocchi): possibile caccia agli stop prima di una vera direzione."
        )
    if sweep_sup:
        levels.append(
            f"Magnete liquidazioni sotto a {sweep_sup.price_mid}: non posizionare stop stretti appena sopra questo livello."
        )
    return levels[:4]


def decide_best_strategy(
    meta: MetaState,
    sec1: Section1Context,
    sec2: Section2Technical,
) -> Section3Decision:
    supports, resistances = _sorted_zones(sec2)
    watch_levels = _build_watch_levels(meta, sec2, supports, resistances)

    evals: list[StrategyEvaluation] = [
        _evaluate_mean_reversion("LONG", meta, sec1, sec2, supports, resistances),
        _evaluate_mean_reversion("SHORT", meta, sec1, sec2, supports, resistances),
        _evaluate_trend_pullback("LONG", meta, sec1, sec2, supports, resistances),
        _evaluate_trend_pullback("SHORT", meta, sec1, sec2, supports, resistances),
        _evaluate_volatility_breakout("LONG", meta, sec1, sec2, supports, resistances),
        _evaluate_volatility_breakout("SHORT", meta, sec1, sec2, supports, resistances),
    ]

    global_vetos: list[str] = []
    if sec1.news_risk.veto:
        global_vetos.append(f"NEWS VETO attivo (score={sec1.news_risk.score})")
    if sec1.btc_veto and meta.symbol != "BTCUSDT":
        global_vetos.append(f"BTC VETO attivo (variazione 15m={sec1.btc_15m_change_pct}%)")

    if global_vetos:
        for ev in evals:
            ev.status = "VETO"
            ev.reasons_con.insert(0, " | ".join(global_vetos))

    candidates = [e for e in evals if e.status == "CANDIDATE" and e.trade_plan is not None]
    candidates.sort(
        key=lambda e: (e.trade_plan.expected_value_r, e.regime_fit),  # type: ignore[union-attr]
        reverse=True,
    )

    if candidates:
        winner = candidates[0]
        winner.status = "SELECTED"
        evals.append(
            StrategyEvaluation(
                strategy="CASH",
                direction="CASH",
                status="REJECTED",
                regime_fit=round(1.0 - winner.regime_fit, 3),
                reasons_con=[
                    f"Superata da {winner.strategy} con vantaggio statistico positivo (EV_R=+{winner.trade_plan.expected_value_r}R)"  # type: ignore[union-attr]
                ],
            )
        )
        pending_plans = _build_pending_limit_plans(
            meta, sec1, sec2, supports, resistances, selected_strategy=winner.strategy
        )
        other_best = candidates[1] if len(candidates) > 1 else None
        comp_note = (
            f" Preferita a {other_best.strategy} per migliore aspettativa per unita di rischio "
            f"(+{winner.trade_plan.expected_value_r}R vs +{other_best.trade_plan.expected_value_r}R)."  # type: ignore[union-attr]
            if other_best and other_best.trade_plan
            else " Tutte le altre strategie risultano vetate o con valore atteso/R:R insufficienti nel regime attuale."
        )
        summary = (
            f"Scelta {winner.strategy} (R:R netto {winner.trade_plan.rr_net}, "  # type: ignore[union-attr]
            f"Win Rate stimato {winner.trade_plan.estimated_win_rate*100:.1f}% vs break-even "  # type: ignore[union-attr]
            f"{winner.trade_plan.breakeven_win_rate*100:.1f}%, EV +{winner.trade_plan.expected_value_pct}% / "  # type: ignore[union-attr]
            f"+{winner.trade_plan.expected_value_r}R).{comp_note}"  # type: ignore[union-attr]
        )
        return Section3Decision(
            selected_strategy=winner.strategy,
            action=winner.direction,
            trade_plan=winner.trade_plan,
            evaluations=evals,
            pending_plans=pending_plans,
            watch_levels=watch_levels,
            explanation_summary=summary,
        )

    pending_plans = _build_pending_limit_plans(
        meta, sec1, sec2, supports, resistances, selected_strategy="CASH"
    )
    cash_reasons = global_vetos if global_vetos else [
        f"Nessuna strategia raggiunge soglie positive di fit, R:R netto ed EV nel contesto attuale ({sec1.regime.state}, ER={sec1.regime.efficiency_ratio_1h}, VR={sec1.regime.volatility_ratio}, Macro4H={sec2.macro_bias_4h:+d}).",
        "Restare flat preserva il capitale da fee e falsi segnali.",
    ]
    evals.append(
        StrategyEvaluation(
            strategy="CASH",
            direction="CASH",
            status="SELECTED",
            regime_fit=1.0,
            reasons_pro=cash_reasons,
        )
    )
    pending_hint = (
        f" Trovate {len(pending_plans)} zone di monitoraggio ad EV potenziale sui livelli chiave."
        if pending_plans
        else ""
    )
    summary = (
        f"Scelta CASH (No-Trade immediato) su {meta.symbol} a {meta.price}: "
        + (" ".join(global_vetos) if global_vetos else "nessuna strategia offre un vantaggio statistico positivo a mercato adesso.")
        + pending_hint
    )
    return Section3Decision(
        selected_strategy="CASH",
        action="CASH",
        trade_plan=None,
        evaluations=evals,
        pending_plans=pending_plans,
        watch_levels=watch_levels,
        explanation_summary=summary,
    )