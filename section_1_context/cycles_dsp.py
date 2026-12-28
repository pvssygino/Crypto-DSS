# section_1_context/cycles_dsp.py
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from data_engine.bybit_client import compute_atr
from schemas.state import CycleDSPState


def _roofing_filter(prices: np.ndarray, hp_period: int = 48, lp_period: int = 8) -> np.ndarray:
    """Stadio 1: Passa-Alto 2° ordine (taglio 48) + Super Smoother 2° ordine (taglio 8)."""
    n = len(prices)
    hp = np.zeros(n, dtype=float)
    ss = np.zeros(n, dtype=float)

    # Coefficienti Passa-Alto (Ehlers)
    ang_hp = 0.707 * 2.0 * math.pi / hp_period
    alpha1 = (math.cos(ang_hp) + math.sin(ang_hp) - 1.0) / math.cos(ang_hp)
    hp_c1 = (1.0 - alpha1 / 2.0) ** 2
    hp_c2 = 2.0 * (1.0 - alpha1)
    hp_c3 = -((1.0 - alpha1) ** 2)

    # Coefficienti Super Smoother (Passa-Basso)
    a1 = math.exp(-1.414 * math.pi / lp_period)
    b1 = 2.0 * a1 * math.cos(1.414 * math.pi / lp_period)
    ss_c2 = b1
    ss_c3 = -(a1 * a1)
    ss_c1 = 1.0 - ss_c2 - ss_c3

    for i in range(2, n):
        hp[i] = (
            hp_c1 * (prices[i] - 2.0 * prices[i - 1] + prices[i - 2])
            + hp_c2 * hp[i - 1]
            + hp_c3 * hp[i - 2]
        )
        ss[i] = ss_c1 * 0.5 * (hp[i] + hp[i - 1]) + ss_c2 * ss[i - 1] + ss_c3 * ss[i - 2]

    return ss


def _dominant_period_series(
    x: np.ndarray,
    min_period: int = 8,
    max_period: int = 48,
    corr_window: int = 10,
) -> np.ndarray:
    """Stadio 2: Periodogramma su Autocorrelazione (causale barra per barra)."""
    n = len(x)
    lags = np.arange(min_period, max_period + 1)
    periods = np.arange(min_period, max_period + 1, dtype=float)
    num_p = len(periods)

    # Matrici coseno/seno precalcolate per la DFT sui lag di autocorrelazione
    angles = 2.0 * math.pi * np.outer(lags, 1.0 / periods)
    cos_mat = np.cos(angles)
    sin_mat = np.sin(angles)

    dom_period = np.full(n, 20.0, dtype=float)
    smooth_pwr = np.zeros(num_p, dtype=float)

    start_idx = max_period + corr_window
    for i in range(start_idx, n):
        base = x[i - corr_window + 1 : i + 1]
        base_centered = base - base.mean()
        base_norm = np.linalg.norm(base_centered)

        rho = np.zeros(len(lags), dtype=float)
        if base_norm > 1e-12:
            for k, lag in enumerate(lags):
                shifted = x[i - lag - corr_window + 1 : i - lag + 1]
                sh_centered = shifted - shifted.mean()
                sh_norm = np.linalg.norm(sh_centered)
                if sh_norm > 1e-12:
                    rho[k] = float(np.dot(base_centered, sh_centered) / (base_norm * sh_norm))

        cos_part = rho @ cos_mat
        sin_part = rho @ sin_mat
        raw_pwr = cos_part * cos_part + sin_part * sin_part

        # Smussatura esponenziale dello spettro
        smooth_pwr = 0.2 * raw_pwr + 0.8 * smooth_pwr
        max_p = float(smooth_pwr.max())

        if max_p > 1e-12:
            norm_pwr = smooth_pwr / max_p
            # Baricentro spettrale sulle componenti oltre il 50% del picco
            mask = norm_pwr >= 0.5
            weights = np.where(mask, norm_pwr, 0.0)
            w_sum = float(weights.sum())
            if w_sum > 1e-12:
                dom_period[i] = float(np.clip(np.dot(periods, weights) / w_sum, min_period, max_period))
            else:
                dom_period[i] = dom_period[i - 1]
        else:
            dom_period[i] = dom_period[i - 1]

    return dom_period


def analyze_cycle_dsp(
    df: pd.DataFrame,
    timeframe: str,
    efficiency_ratio: float,
    delta: float = 0.3,
    min_period: int = 8,
    max_period: int = 48,
) -> CycleDSPState:
    """
    Esegue i 4 stadi DSP sulle candele chiuse (esclude l'ultima barra ancora in formazione).
    Richiede almeno ~120 candele per stabilizzare filtri e spettro.
    """
    closed = df.iloc[:-1].reset_index(drop=True)
    if len(closed) < 100:
        raise ValueError(f"Servono almeno 100 candele chiuse per il modulo DSP ({timeframe}).")

    prices = closed["close"].to_numpy(dtype=float)
    atr_series = compute_atr(closed, period=14)
    current_atr = float(atr_series.iloc[-1])

    # Stadio 1 e 2
    x = _roofing_filter(prices, hp_period=max_period, lp_period=min_period)
    t_dom_arr = _dominant_period_series(x, min_period=min_period, max_period=max_period)

    # Stadio 3: Risonatore Passa-Banda Adattivo + Quadratura
    n = len(x)
    in_phase = np.zeros(n, dtype=float)
    quadrature = np.zeros(n, dtype=float)

    for i in range(2, n):
        t_dom = float(np.clip(t_dom_arr[i], min_period, max_period))
        beta = math.cos(2.0 * math.pi / t_dom)
        gamma = 1.0 / math.cos(2.0 * math.pi * delta / t_dom)
        alpha = gamma - math.sqrt(max(gamma * gamma - 1.0, 0.0))

        in_phase[i] = (
            0.5 * (1.0 - alpha) * (x[i] - x[i - 2])
            + beta * (1.0 + alpha) * in_phase[i - 1]
            - alpha * in_phase[i - 2]
        )
        quadrature[i] = (t_dom / (2.0 * math.pi)) * (in_phase[i] - in_phase[i - 1])

    last_i = float(in_phase[-1])
    last_q = float(quadrature[-1])
    last_t_dom = float(t_dom_arr[-1])

   # Fase calibrata: 0° = minimo ciclico, 180° = massimo ciclico
    phase_deg = round(math.degrees(math.atan2(last_q, -last_i)) % 360.0, 1) % 360.0
    amplitude = math.hypot(last_i, last_q)

    # Stadio 4: Cycle SNR e Gate di affidabilità
    cycle_snr = amplitude / current_atr if current_atr > 1e-12 else 0.0
    cycle_reliable = (cycle_snr >= 0.5) and (efficiency_ratio < 0.55)

    if phase_deg < 90.0:
        quadrant = "EARLY_UP"
    elif phase_deg < 180.0:
        quadrant = "LATE_UP"
    elif phase_deg < 270.0:
        quadrant = "EARLY_DOWN"
    else:
        quadrant = "LATE_DOWN"

    return CycleDSPState(
        timeframe=timeframe,
        dominant_period_bars=round(last_t_dom, 2),
        phase_deg=phase_deg,
        quadrant=quadrant,
        amplitude=round(amplitude, 4),
        cycle_snr=round(cycle_snr, 3),
        cycle_reliable=cycle_reliable,
    )
