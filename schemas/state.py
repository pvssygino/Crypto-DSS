# schemas/state.py
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class MetaState(BaseModel):
    symbol: str
    exchange: str = "bybit_linear"
    timestamp_utc: str
    price: float
    atr_15m: float
    atr_1h: float


class NewsEvent(BaseModel):
    title: str
    source: str
    published_utc: str
    impact: float = Field(ge=0.0, le=1.0)
    polarity: Literal[-1, 0, 1]
    decayed_weight: float


class NewsRiskState(BaseModel):
    score: float
    veto: bool
    active_events: list[NewsEvent] = Field(default_factory=list)


class OrderBookWall(BaseModel):
    side: Literal["BID", "ASK"]
    price: float
    size_usd: float
    zscore: float


class DerivativesFlowState(BaseModel):
    obi_1pct: float = Field(ge=-1.0, le=1.0)
    cvd_absorption_15m: float
    oi_delta_1h_pct: float
    oi_price_quadrant: Literal[
        "NEW_LONGS", "SHORT_COVERING", "NEW_SHORTS", "LONG_LIQUIDATION", "NEUTRAL"
    ]
    funding_rate_current: float
    funding_zscore_30d: float
    ob_walls: list[OrderBookWall] = Field(default_factory=list)


class RegimeState(BaseModel):
    efficiency_ratio_1h: float = Field(ge=0.0, le=1.0)
    volatility_ratio: float
    state: Literal["TRENDING_UP", "TRENDING_DOWN", "RANGING", "HIGH_VOL_CHAOS"]


class CycleDSPState(BaseModel):
    timeframe: str
    dominant_period_bars: float
    phase_deg: float = Field(ge=0.0, lt=360.0)
    quadrant: Literal["EARLY_UP", "LATE_UP", "EARLY_DOWN", "LATE_DOWN"]
    amplitude: float
    cycle_snr: float
    cycle_reliable: bool


class LiquidationCluster(BaseModel):
    price: float
    intensity: float = Field(ge=0.0, le=1.0)


class EstimatedLiquidationsState(BaseModel):
    above_clusters: list[LiquidationCluster] = Field(default_factory=list)
    below_clusters: list[LiquidationCluster] = Field(default_factory=list)


class Section1Context(BaseModel):
    news_risk: NewsRiskState
    btc_veto: bool
    btc_15m_change_pct: float
    derivatives_flow: DerivativesFlowState
    regime: RegimeState
    cycle_4h: CycleDSPState
    cycle_1h: CycleDSPState
    estimated_liquidations: EstimatedLiquidationsState


# --- Sezione 2: Analisi Tecnica Multi-Timeframe ---


class VolumeProfileState(BaseModel):
    poc: float
    vah: float
    val: float


class RoomToMoveState(BaseModel):
    to_nearest_support: float | None = None
    to_nearest_resistance: float | None = None


class PriceZone(BaseModel):
    type: Literal["SUPPORT", "RESISTANCE"]
    price_low: float
    price_high: float
    price_mid: float
    strength: float = Field(ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
    touches: int = 0
    is_sweep_target: bool = False


class Section2Technical(BaseModel):
    mtf_alignment: float = Field(ge=-1.0, le=1.0)
    timeframe_biases: dict[str, int]
    macro_bias_4h: int = 0       # -1 ribassista, 0 transizione, +1 rialzista (4H EMA200)
    btc_macro_bias_4h: int = 0   # -1 ribassista, 0 transizione, +1 rialzista (BTC 4H EMA200)
    vwap_daily: float
    vwap_std: float
    vwap_zscore: float
    volume_profile: VolumeProfileState
    room_to_move_atr: RoomToMoveState
    zones: list[PriceZone] = Field(default_factory=list)


# --- Sezione 3: Motore Decisionale, R:R, Piani Pendenti ed Explainability ---


class TradePlan(BaseModel):
    entry_type: Literal["LIMIT_POST_ONLY", "MARKET_TAKER"]
    entry_price: float
    stop_loss: float
    take_profit: float
    sl_pct: float
    tp_pct: float
    fee_roundtrip_win_pct: float
    fee_roundtrip_loss_pct: float
    rr_net: float
    breakeven_win_rate: float
    estimated_win_rate: float
    expected_value_pct: float
    expected_value_r: float


class PendingLimitSetup(BaseModel):
    strategy: str
    direction: Literal["LONG", "SHORT"]
    distance_pct: float
    distance_atr: float
    zone_strength: float
    regime_fit: float = 0.0
    zone_sources: list[str] = Field(default_factory=list)
    projected_vwap_zscore: float | None = None
    trade_plan: TradePlan
    rationale: str


class StrategyEvaluation(BaseModel):
    strategy: str
    direction: Literal["LONG", "SHORT", "CASH"]
    status: Literal["SELECTED", "CANDIDATE", "REJECTED", "VETO"]
    regime_fit: float = Field(ge=0.0, le=1.0)
    trade_plan: TradePlan | None = None
    reasons_pro: list[str] = Field(default_factory=list)
    reasons_con: list[str] = Field(default_factory=list)


class Section3Decision(BaseModel):
    selected_strategy: str
    action: Literal["LONG", "SHORT", "CASH"]
    trade_plan: TradePlan | None = None
    evaluations: list[StrategyEvaluation] = Field(default_factory=list)
    pending_plans: list[PendingLimitSetup] = Field(default_factory=list)
    watch_levels: list[str] = Field(default_factory=list)
    explanation_summary: str


class SystemState(BaseModel):
    meta: MetaState
    section_1_context: Section1Context
    section_2_technical: Section2Technical
    section_3_decision: Section3Decision
