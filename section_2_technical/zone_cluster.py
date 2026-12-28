# section_2_technical/zone_cluster.py
from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from schemas.state import (
    PriceZone,
    RoomToMoveState,
    Section1Context,
    Section2Technical,
)
from section_2_technical.mtf_structure import (
    compute_macro_bias_4h,
    compute_mtf_alignment,
    find_swings,
)
from section_2_technical.volume_vwap import compute_daily_vwap, compute_volume_profile


@dataclass
class _CandidatePoint:
    price: float
    source: str
    tf_weight: float = 0.0
    is_swing: bool = False
    ob_side: str | None = None
    ob_zscore: float = 0.0
    elm_intensity: float = 0.0
    vpvr_boost: float = 0.0


def _round_price(price: float) -> float:
    ap = abs(price)
    if ap >= 1000.0:
        return round(price, 2)
    if ap >= 1.0:
        return round(price, 4)
    if ap >= 0.05:
        return round(price, 5)
    return round(price, 6)


def _lookup_vol_density(price: float, bin_size: float, density_map: dict[int, float]) -> float:
    if not density_map or bin_size <= 0:
        return 0.0
    center = int(price // bin_size)
    return max(density_map.get(b, 0.0) for b in (center - 1, center, center + 1))


def build_section_2(
    klines_15m: pd.DataFrame,
    klines_1h: pd.DataFrame,
    klines_4h: pd.DataFrame,
    current_price: float,
    atr_15m: float,
    atr_1h: float,
    sec1: Section1Context,
    btc_klines_4h: pd.DataFrame | None = None,
) -> Section2Technical:
    # 1. Allineamento Multi-Timeframe + Macro Regime 4H EMA 200 (Coin + BTC)
    mtf_alignment, tf_biases = compute_mtf_alignment(klines_4h, klines_1h, klines_15m)
    macro_bias_4h = compute_macro_bias_4h(klines_4h)
    btc_macro_bias_4h = (
        compute_macro_bias_4h(btc_klines_4h)
        if btc_klines_4h is not None
        else macro_bias_4h
    )

    # 2. VWAP Giornaliero e Volume Profile
    vwap_daily, vwap_std, vwap_zscore = compute_daily_vwap(klines_15m)
    vp_state, vp_bin_size, vp_density = compute_volume_profile(klines_1h)

    # 3. Raccolta candidati da tutte le fonti ortogonali
    candidates: list[_CandidatePoint] = []

    for sw in (
        find_swings(klines_4h, "4H", 1.0, left=3, right=3, max_per_side=8)
        + find_swings(klines_1h, "1H", 0.6, left=3, right=3, max_per_side=8)
        + find_swings(klines_15m, "15M", 0.3, left=3, right=3, max_per_side=6)
    ):
        candidates.append(
            _CandidatePoint(
                price=sw.price,
                source=f"{sw.timeframe}_SWING",
                tf_weight=sw.tf_weight,
                is_swing=True,
            )
        )

    candidates.append(_CandidatePoint(price=vwap_daily, source="DAILY_VWAP", tf_weight=0.5))
    candidates.append(_CandidatePoint(price=vp_state.poc, source="VPVR_POC", vpvr_boost=0.85))
    candidates.append(_CandidatePoint(price=vp_state.vah, source="VPVR_VAH", vpvr_boost=0.60))
    candidates.append(_CandidatePoint(price=vp_state.val, source="VPVR_VAL", vpvr_boost=0.60))

    for wall in sec1.derivatives_flow.ob_walls:
        candidates.append(
            _CandidatePoint(
                price=wall.price,
                source="OB_WALL",
                ob_side=wall.side,
                ob_zscore=wall.zscore,
            )
        )

    for cl in sec1.estimated_liquidations.above_clusters + sec1.estimated_liquidations.below_clusters:
        candidates.append(
            _CandidatePoint(
                price=cl.price,
                source="ELM_CLUSTER",
                elm_intensity=cl.intensity,
            )
        )

    candidates = [
        c for c in candidates if current_price * 0.88 <= c.price <= current_price * 1.12
    ]
    candidates.sort(key=lambda c: c.price)

    # 4. Clustering 1D (tolleranza ~ 0.45 ATR 1H)
    cluster_tol = max(0.45 * atr_1h, current_price * 0.002)
    clusters: list[list[_CandidatePoint]] = []
    for pt in candidates:
        if not clusters:
            clusters.append([pt])
            continue
        cluster_anchor = sum(p.price for p in clusters[-1]) / len(clusters[-1])
        if abs(pt.price - cluster_anchor) <= cluster_tol:
            clusters[-1].append(pt)
        else:
            clusters.append([pt])

    # 5. Scoring W(L) e classificazione Muro vs Sweep Target
    half_band = 0.20 * atr_1h
    zones: list[PriceZone] = []

    for cl in clusters:
        weights = [
            max(p.tf_weight, p.vpvr_boost, min(p.ob_zscore / 8.0, 1.0), p.elm_intensity, 0.25)
            for p in cl
        ]
        price_mid = sum(p.price * w for p, w in zip(cl, weights)) / sum(weights)
        price_low = min(min(p.price for p in cl), price_mid - half_band)
        price_high = max(max(p.price for p in cl), price_mid + half_band)

        zone_type = "SUPPORT" if price_mid <= current_price else "RESISTANCE"
        expected_wall_side = "BID" if zone_type == "SUPPORT" else "ASK"

        sources = sorted({p.source for p in cl})
        touches = sum(1 for p in cl if p.is_swing)

        tf_score = min(max((p.tf_weight for p in cl), default=0.0), 1.0)
        if "DAILY_VWAP" in sources and tf_score < 1.0:
            tf_score = min(tf_score + 0.15, 1.0)

        vol_density = max(
            _lookup_vol_density(price_mid, vp_bin_size, vp_density),
            max((p.vpvr_boost for p in cl), default=0.0),
        )

        matching_walls = [p.ob_zscore for p in cl if p.ob_side == expected_wall_side]
        ob_wall_score = min(max(matching_walls) / 8.0, 1.0) if matching_walls else 0.0
        elm_max = max((p.elm_intensity for p in cl), default=0.0)

        strength = 0.45 * tf_score + 0.30 * vol_density + 0.25 * ob_wall_score
        if len(sources) >= 3:
            strength += 0.10
        strength = min(strength, 1.0)

        is_sweep_target = (
            (elm_max >= 0.60 and ob_wall_score < 0.50)
            or (touches >= 3 and ob_wall_score == 0.0)
        )

        if strength < 0.22 and not is_sweep_target:
            continue

        zones.append(
            PriceZone(
                type=zone_type,
                price_low=_round_price(price_low),
                price_high=_round_price(price_high),
                price_mid=_round_price(price_mid),
                strength=round(strength, 3),
                sources=sources,
                touches=touches,
                is_sweep_target=is_sweep_target,
            )
        )

    supports = sorted([z for z in zones if z.type == "SUPPORT"], key=lambda z: z.price_mid, reverse=True)[:4]
    resistances = sorted([z for z in zones if z.type == "RESISTANCE"], key=lambda z: z.price_mid)[:4]
    selected_zones = supports + resistances

    # 6. Spazio operativo normalizzato in ATR 15m
    to_sup = (
        round(max(0.0, (current_price - supports[0].price_mid) / atr_15m), 2)
        if supports and atr_15m > 1e-12
        else None
    )
    to_res = (
        round(max(0.0, (resistances[0].price_mid - current_price) / atr_15m), 2)
        if resistances and atr_15m > 1e-12
        else None
    )

    return Section2Technical(
        mtf_alignment=mtf_alignment,
        timeframe_biases=tf_biases,
        macro_bias_4h=macro_bias_4h,
        btc_macro_bias_4h=btc_macro_bias_4h,
        vwap_daily=_round_price(vwap_daily),
        vwap_std=_round_price(vwap_std),
        vwap_zscore=vwap_zscore,
        volume_profile=vp_state,
        room_to_move_atr=RoomToMoveState(
            to_nearest_support=to_sup,
            to_nearest_resistance=to_res,
        ),
        zones=selected_zones,
    )