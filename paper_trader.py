# paper_trader.py
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
import time
import numpy as np
import pandas as pd

from data_engine.bybit_client import BybitPublicClient
from scanner import DEFAULT_WATCHLIST, scan_watchlist
from schemas.state import SystemState
from section_3_decision.ev_engine import (
    BYBIT_MAKER_FEE_PCT,
    BYBIT_TAKER_FEE_PCT,
    MARKET_SLIPPAGE_PCT,
    round_price,
)

DB_PATH = Path("data") / "paper_trades.db"
LOG_PATH = Path("data") / "paper_trader.log"
MS_1M = 60 * 1000
LIMIT_TTL_MIN = 30        # Validita ordine LIMIT_POST_ONLY (2 barre 15m)
MAX_HOLD_HOURS = 12.0     # Time-stop intraday (48 barre 15m)
SCAN_TIMEOUT_SEC = 180.0  # Watchdog massimo per una scansione 15m
POLL_TIMEOUT_SEC = 45.0   # Watchdog massimo per aggiornamento 1m


def _now_ms() -> int:
    return int(time.time() * 1000)


def _fmt_ts(ms: int | None) -> str:
    if not ms:
        return "-"
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _to_epoch_ms(series: pd.Series) -> np.ndarray:
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return ((series - epoch) // pd.Timedelta("1ms")).to_numpy(dtype=np.int64)


def _log(msg: str) -> None:
    """Stampa subito su console (flush) e registra su data/paper_trader.log."""
    print(msg, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
    except Exception:
        pass


def _enable_windows_daemon_guards() -> None:
    """
    Su Windows:
      1. Disattiva QuickEdit Mode nella console (evita freeze al clic del mouse).
      2. Impedisce lo sleep automatico del sistema finche il bot gira (schermo libero di spegnersi).
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        std_in = -10
        enable_quick_edit = 0x0040
        enable_extended_flags = 0x0080
        h_in = kernel32.GetStdHandle(std_in)
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(h_in, ctypes.byref(mode)):
            new_mode = (mode.value & ~enable_quick_edit) | enable_extended_flags
            kernel32.SetConsoleMode(h_in, new_mode)

        es_continuous = 0x80000000
        es_system_required = 0x00000001
        kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    except Exception:
        pass


def _restore_windows_power_state() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        es_continuous = 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)
    except Exception:
        pass


def _run_with_timeout(fn, timeout_sec: float, *args, **kwargs):
    """Esegue fn con watchdog: in caso di blocco di rete non congela il thread principale."""
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(fn, *args, **kwargs)
    try:
        res = fut.result(timeout=timeout_sec)
        pool.shutdown(wait=True)
        return res
    except FuturesTimeoutError:
        pool.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(f"Operazione bloccata oltre {timeout_sec:.0f}s (watchdog attivato)")
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise


class PaperAccountDB:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS account_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                strategy TEXT NOT NULL,
                direction TEXT NOT NULL,
                entry_type TEXT NOT NULL,
                status TEXT NOT NULL,              -- PENDING_FILL | OPEN | CLOSED | EXPIRED
                created_at_ms INTEGER NOT NULL,
                expires_at_ms INTEGER NOT NULL,
                filled_at_ms INTEGER,
                closed_at_ms INTEGER,
                next_check_ms INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                sl_pct REAL NOT NULL,
                tp_pct REAL NOT NULL,
                rr_net REAL NOT NULL,
                estimated_wr REAL NOT NULL,
                ev_r_estimated REAL NOT NULL,
                notional_usd REAL NOT NULL,
                qty REAL NOT NULL,
                risk_usd REAL NOT NULL,
                last_price REAL NOT NULL,
                exit_price REAL,
                exit_reason TEXT,
                realized_pnl_usd REAL DEFAULT 0.0,
                realized_pnl_pct REAL DEFAULT 0.0,
                realized_r REAL DEFAULT 0.0
            )
            """
        )
        self.conn.commit()

    def ensure_account(self, initial_balance: float, risk_pct: float, max_leverage: float) -> None:
        cur = self.conn.cursor()
        row = cur.execute("SELECT value FROM account_meta WHERE key = 'initial_balance'").fetchone()
        if row is None:
            now_iso = datetime.now(timezone.utc).isoformat()
            cur.executemany(
                "INSERT OR REPLACE INTO account_meta(key, value) VALUES (?, ?)",
                [
                    ("initial_balance", f"{initial_balance:.4f}"),
                    ("risk_pct", f"{risk_pct:.4f}"),
                    ("max_leverage", f"{max_leverage:.4f}"),
                    ("started_utc", now_iso),
                ],
            )
            self.conn.commit()

    def reset(self, initial_balance: float, risk_pct: float, max_leverage: float) -> None:
        cur = self.conn.cursor()
        cur.execute("DELETE FROM trades")
        cur.execute("DELETE FROM account_meta")
        self.conn.commit()
        self.ensure_account(initial_balance, risk_pct, max_leverage)

    def get_meta(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT key, value FROM account_meta").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def get_realized_equity(self) -> float:
        meta = self.get_meta()
        init_bal = float(meta.get("initial_balance", "10000.0"))
        row = self.conn.execute(
            "SELECT COALESCE(SUM(realized_pnl_usd), 0.0) AS tot FROM trades WHERE status = 'CLOSED'"
        ).fetchone()
        return init_bal + float(row["tot"])

    def get_active_trades(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM trades WHERE status IN ('PENDING_FILL', 'OPEN') ORDER BY id ASC"
        ).fetchall()

    def get_closed_trades(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM trades WHERE status = 'CLOSED' ORDER BY closed_at_ms ASC"
        ).fetchall()

    def count_expired(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM trades WHERE status = 'EXPIRED'").fetchone()
        return int(row["c"])

    def insert_pending_order(self, st: SystemState, risk_pct: float, max_leverage: float) -> int:
        s3 = st.section_3_decision
        plan = s3.trade_plan
        assert plan is not None

        equity = max(self.get_realized_equity(), 100.0)
        sl_net_pct = plan.sl_pct + plan.fee_roundtrip_loss_pct
        target_risk_usd = equity * (risk_pct / 100.0)
        raw_notional = target_risk_usd / (sl_net_pct / 100.0)
        max_notional = equity * max_leverage
        notional_usd = min(raw_notional, max_notional)
        actual_risk_usd = notional_usd * (sl_net_pct / 100.0)
        qty = notional_usd / plan.entry_price

        now_ms = _now_ms()
        next_min_ms = ((now_ms // MS_1M) + 1) * MS_1M
        expires_ms = now_ms + LIMIT_TTL_MIN * MS_1M

        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO trades (
                symbol, strategy, direction, entry_type, status,
                created_at_ms, expires_at_ms, next_check_ms,
                entry_price, stop_loss, take_profit, sl_pct, tp_pct,
                rr_net, estimated_wr, ev_r_estimated,
                notional_usd, qty, risk_usd, last_price
            ) VALUES (?, ?, ?, ?, 'PENDING_FILL', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                st.meta.symbol,
                s3.selected_strategy,
                s3.action,
                plan.entry_type,
                now_ms,
                expires_ms,
                next_min_ms,
                plan.entry_price,
                plan.stop_loss,
                plan.take_profit,
                plan.sl_pct,
                plan.tp_pct,
                plan.rr_net,
                plan.estimated_win_rate,
                plan.expected_value_r,
                round(notional_usd, 2),
                round(qty, 6),
                round(actual_risk_usd, 2),
                st.meta.price,
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def mark_filled(self, trade_id: int, filled_at_ms: int, next_check_ms: int, last_price: float) -> None:
        self.conn.execute(
            """
            UPDATE trades
            SET status = 'OPEN', filled_at_ms = ?, next_check_ms = ?, last_price = ?
            WHERE id = ?
            """,
            (filled_at_ms, next_check_ms, last_price, trade_id),
        )
        self.conn.commit()

    def mark_expired(self, trade_id: int, closed_at_ms: int, last_price: float) -> None:
        self.conn.execute(
            """
            UPDATE trades
            SET status = 'EXPIRED', closed_at_ms = ?, exit_reason = 'EXPIRED', last_price = ?
            WHERE id = ?
            """,
            (closed_at_ms, last_price, trade_id),
        )
        self.conn.commit()

    def mark_closed(
        self,
        trade_id: int,
        closed_at_ms: int,
        exit_price: float,
        exit_reason: str,
        pnl_usd: float,
        pnl_pct: float,
        realized_r: float,
    ) -> None:
        self.conn.execute(
            """
            UPDATE trades
            SET status = 'CLOSED', closed_at_ms = ?, exit_price = ?, exit_reason = ?,
                last_price = ?, realized_pnl_usd = ?, realized_pnl_pct = ?, realized_r = ?
            WHERE id = ?
            """,
            (
                closed_at_ms,
                round_price(exit_price),
                exit_reason,
                round_price(exit_price),
                round(pnl_usd, 2),
                round(pnl_pct, 3),
                round(realized_r, 3),
                trade_id,
            ),
        )
        self.conn.commit()

    def update_progress(self, trade_id: int, next_check_ms: int, last_price: float) -> None:
        self.conn.execute(
            "UPDATE trades SET next_check_ms = ?, last_price = ? WHERE id = ?",
            (next_check_ms, round_price(last_price), trade_id),
        )
        self.conn.commit()


def _compute_pnl(
    direction: str,
    entry_type: str,
    entry_price: float,
    exit_price: float,
    notional_usd: float,
    risk_usd: float,
    exit_reason: str,
) -> tuple[float, float, float]:
    """Calcola PnL netto in USDT, % e R dopo fee reali Bybit VIP 0 + slippage."""
    if direction == "LONG":
        gross_pct = (exit_price - entry_price) / entry_price * 100.0
    else:
        gross_pct = (entry_price - exit_price) / entry_price * 100.0

    entry_cost = (
        BYBIT_MAKER_FEE_PCT
        if entry_type == "LIMIT_POST_ONLY"
        else (BYBIT_TAKER_FEE_PCT + MARKET_SLIPPAGE_PCT)
    )
    exit_cost = (
        BYBIT_MAKER_FEE_PCT
        if exit_reason == "TP"
        else (BYBIT_TAKER_FEE_PCT + MARKET_SLIPPAGE_PCT)
    )
    net_pct = gross_pct - entry_cost - exit_cost
    pnl_usd = notional_usd * (net_pct / 100.0)
    realized_r = pnl_usd / risk_usd if risk_usd > 1e-9 else 0.0
    return pnl_usd, net_pct, realized_r


def update_open_and_pending_orders(db: PaperAccountDB) -> list[str]:
    """
    Aggiorna ordini PENDING_FILL e posizioni OPEN usando le candele 1m di Bybit.
    Restituisce la lista di eventi testuali (FILL, TP, SL, TIME_STOP, EXPIRED).
    """
    active = db.get_active_trades()
    if not active:
        return []

    events: list[str] = []
    now_ms = _now_ms()
    symbols = sorted({r["symbol"] for r in active})
    klines_map: dict[str, pd.DataFrame] = {}

    with BybitPublicClient(timeout=10.0) as client:
        for sym in symbols:
            try:
                klines_map[sym] = client.get_klines(sym, interval="1", limit=60)
            except Exception as exc:
                events.append(f"[WARN] Errore lettura 1m {sym}: {exc}")

    for row in active:
        sym = row["symbol"]
        df1m = klines_map.get(sym)
        if df1m is None or df1m.empty:
            continue

        ts_arr = _to_epoch_ms(df1m["timestamp"])
        lows = df1m["low"].to_numpy(dtype=float)
        highs = df1m["high"].to_numpy(dtype=float)
        closes = df1m["close"].to_numpy(dtype=float)
        last_close = float(closes[-1])

        status = row["status"]
        direction = row["direction"]
        entry_price = float(row["entry_price"])
        stop_loss = float(row["stop_loss"])
        take_profit = float(row["take_profit"])
        next_check_ms = int(row["next_check_ms"])
        filled_at_ms = int(row["filled_at_ms"]) if row["filled_at_ms"] is not None else None
        last_closed_next_ms = next_check_ms

        closed_in_loop = False

        for idx in range(len(ts_arr)):
            bar_open_ms = int(ts_arr[idx])
            bar_close_ms = bar_open_ms + MS_1M
            is_closed_bar = bar_close_ms <= now_ms

            if bar_open_ms < next_check_ms:
                continue

            lo = float(lows[idx])
            hi = float(highs[idx])

            if status == "PENDING_FILL":
                if bar_open_ms > int(row["expires_at_ms"]):
                    db.mark_expired(row["id"], int(row["expires_at_ms"]), last_close)
                    events.append(
                        f"[EXPIRED #{row['id']}] {sym} {row['strategy']} | Limit {entry_price} non eseguito entro {LIMIT_TTL_MIN}m"
                    )
                    closed_in_loop = True
                    break

                if lo <= entry_price <= hi:
                    filled_at_ms = min(bar_close_ms, now_ms)
                    status = "OPEN"
                    db.mark_filled(row["id"], filled_at_ms, bar_open_ms, last_close)
                    events.append(
                        f"[FILL #{row['id']}] {sym} {row['strategy']} ({direction}) ESEGUITO @ {entry_price} | "
                        f"Nozionale: ${row['notional_usd']:.0f} (1R=${row['risk_usd']:.2f}) | SL: {stop_loss} | TP: {take_profit}"
                    )
                    hit_sl = (lo <= stop_loss) if direction == "LONG" else (hi >= stop_loss)
                    if hit_sl:
                        pnl_usd, pnl_pct, real_r = _compute_pnl(
                            direction, row["entry_type"], entry_price, stop_loss,
                            float(row["notional_usd"]), float(row["risk_usd"]), "SL",
                        )
                        db.mark_closed(row["id"], filled_at_ms, stop_loss, "SL", pnl_usd, pnl_pct, real_r)
                        events.append(
                            f"[CLOSE SL #{row['id']}] {sym} {row['strategy']} @ {stop_loss} | "
                            f"PnL: {pnl_usd:+.2f} USDT ({real_r:+.2f}R)"
                        )
                        closed_in_loop = True
                        break

                if is_closed_bar:
                    last_closed_next_ms = bar_close_ms
                continue

            if status == "OPEN":
                if direction == "LONG":
                    hit_sl = lo <= stop_loss
                    hit_tp = hi >= take_profit
                else:
                    hit_sl = hi >= stop_loss
                    hit_tp = lo <= take_profit

                if hit_sl:
                    close_ms = min(bar_close_ms, now_ms)
                    pnl_usd, pnl_pct, real_r = _compute_pnl(
                        direction, row["entry_type"], entry_price, stop_loss,
                        float(row["notional_usd"]), float(row["risk_usd"]), "SL",
                    )
                    db.mark_closed(row["id"], close_ms, stop_loss, "SL", pnl_usd, pnl_pct, real_r)
                    events.append(
                        f"[CLOSE SL #{row['id']}] {sym} {row['strategy']} @ {stop_loss} | "
                        f"PnL: {pnl_usd:+.2f} USDT ({real_r:+.2f}R)"
                    )
                    closed_in_loop = True
                    break

                if hit_tp:
                    close_ms = min(bar_close_ms, now_ms)
                    pnl_usd, pnl_pct, real_r = _compute_pnl(
                        direction, row["entry_type"], entry_price, take_profit,
                        float(row["notional_usd"]), float(row["risk_usd"]), "TP",
                    )
                    db.mark_closed(row["id"], close_ms, take_profit, "TP", pnl_usd, pnl_pct, real_r)
                    events.append(
                        f"[CLOSE TP #{row['id']}] {sym} {row['strategy']} @ {take_profit} | "
                        f"PnL: {pnl_usd:+.2f} USDT ({real_r:+.2f}R)"
                    )
                    closed_in_loop = True
                    break

                if is_closed_bar:
                    last_closed_next_ms = bar_close_ms

        if closed_in_loop:
            continue

        if status == "PENDING_FILL" and now_ms > int(row["expires_at_ms"]):
            db.mark_expired(row["id"], now_ms, last_close)
            events.append(
                f"[EXPIRED #{row['id']}] {sym} {row['strategy']} | Limit {entry_price} scaduto dopo {LIMIT_TTL_MIN}m"
            )
            continue

        if status == "OPEN" and filled_at_ms is not None:
            held_hours = (now_ms - filled_at_ms) / (3600.0 * 1000.0)
            if held_hours >= MAX_HOLD_HOURS:
                pnl_usd, pnl_pct, real_r = _compute_pnl(
                    direction, row["entry_type"], entry_price, last_close,
                    float(row["notional_usd"]), float(row["risk_usd"]), "TIME_STOP",
                )
                db.mark_closed(row["id"], now_ms, last_close, "TIME_STOP", pnl_usd, pnl_pct, real_r)
                events.append(
                    f"[TIME_STOP #{row['id']}] {sym} {row['strategy']} @ {last_close} dopo {held_hours:.1f}h | "
                    f"PnL: {pnl_usd:+.2f} USDT ({real_r:+.2f}R)"
                )
                continue

        db.update_progress(row["id"], last_closed_next_ms, last_close)

    return events


def _build_scan_diagnostic(states: list[SystemState]) -> str:
    """Riassume in una riga perche lo scanner e in CASH o dove si stanno formando setup."""
    if not states:
        return "Nessuna coin analizzata."

    regimes = Counter(st.section_1_context.regime.state for st in states)
    low_vr = sum(1 for st in states if st.section_1_context.regime.volatility_ratio < 0.85)
    high_snr = sum(1 for st in states if st.section_1_context.cycle_4h.cycle_snr >= 0.90)
    btc_macro = states[0].section_2_technical.btc_macro_bias_4h
    news_risk = states[0].section_1_context.news_risk

    best_pending = None
    for st in states:
        for pp in st.section_3_decision.pending_plans:
            if best_pending is None or pp.trade_plan.expected_value_r > best_pending[1].trade_plan.expected_value_r:
                best_pending = (st.meta.symbol, pp)

    reg_str = ", ".join(f"{k}:{v}" for k, v in regimes.most_common())
    alert_str = (
        f"Top Alert: {best_pending[0]} {best_pending[1].strategy} @ {best_pending[1].trade_plan.entry_price} "
        f"(dist {best_pending[1].distance_pct:.2f}%, EV {best_pending[1].trade_plan.expected_value_r:+.2f}R)"
        if best_pending
        else "Top Alert: nessuno"
    )
    return (
        f"Contesto -> Regimi[{reg_str}] | VR<0.85(veto): {low_vr}/{len(states)} | "
        f"SNR>=0.9: {high_snr}/{len(states)} | BTC Macro4H: {btc_macro:+d} | "
        f"NewsVeto: {news_risk.veto} | {alert_str}"
    )


def run_signal_scan_and_open(
    db: PaperAccountDB,
    symbols: list[str],
    max_per_dir: int,
    risk_pct: float,
    max_leverage: float,
) -> tuple[list[str], int, int, str]:
    """
    Esegue lo scanner v4 con 1 solo worker (evita picchi di rate limit Bybit),
    ordina i segnali ACTIVE per EV (R) e apre ordini demo rispettando il cap di portafoglio.
    """
    states, errors = scan_watchlist(symbols, max_workers=1)
    events: list[str] = []
    for sym, msg in errors:
        events.append(f"[SCAN ERR] {sym}: {msg}")

    diag_line = _build_scan_diagnostic(states)

    candidates = [
        st for st in states
        if st.section_3_decision.action in ("LONG", "SHORT")
        and st.section_3_decision.trade_plan is not None
    ]
    candidates.sort(
        key=lambda st: st.section_3_decision.trade_plan.expected_value_r,  # type: ignore[union-attr]
        reverse=True,
    )

    active = db.get_active_trades()
    active_symbols = {r["symbol"] for r in active}
    dir_counts = {
        "LONG": sum(1 for r in active if r["direction"] == "LONG"),
        "SHORT": sum(1 for r in active if r["direction"] == "SHORT"),
    }

    opened = 0
    for st in candidates:
        sym = st.meta.symbol
        direction = st.section_3_decision.action
        plan = st.section_3_decision.trade_plan
        assert plan is not None

        if sym in active_symbols:
            events.append(f"[SKIP] {sym} {st.section_3_decision.selected_strategy}: posizione/ordine gia attivo")
            continue
        if dir_counts[direction] >= max_per_dir:
            events.append(
                f"[CAP {max_per_dir}] {sym} {st.section_3_decision.selected_strategy} "
                f"(EV {plan.expected_value_r:+.3f}R) saltato: cap {direction} pieno"
            )
            continue

        tid = db.insert_pending_order(st, risk_pct=risk_pct, max_leverage=max_leverage)
        active_symbols.add(sym)
        dir_counts[direction] += 1
        opened += 1
        events.append(
            f"[NEW ORDER #{tid}] {sym} {st.section_3_decision.selected_strategy} | "
            f"LIMIT @ {plan.entry_price} | SL: {plan.stop_loss} (-{plan.sl_pct}%) | "
            f"TP: {plan.take_profit} (+{plan.tp_pct}%) | RR: {plan.rr_net} | EV: {plan.expected_value_r:+.3f}R"
        )

    return events, len(states), opened, diag_line


def print_account_report(db: PaperAccountDB, title: str = "ESTRATTO CONTO DEMO (PAPER TRADER v4)") -> None:
    meta = db.get_meta()
    init_bal = float(meta.get("initial_balance", "10000.0"))
    risk_pct = float(meta.get("risk_pct", "1.0"))
    started = meta.get("started_utc", "-")[:19].replace("T", " ")

    closed = db.get_closed_trades()
    active = db.get_active_trades()
    expired_cnt = db.count_expired()

    realized_usd = sum(float(r["realized_pnl_usd"]) for r in closed)
    realized_r = sum(float(r["realized_r"]) for r in closed)
    realized_equity = init_bal + realized_usd

    floating_usd = 0.0
    floating_r = 0.0
    open_rows: list[tuple] = []
    pending_rows = []
    for r in active:
        if r["status"] == "OPEN":
            f_usd, f_pct, f_r = _compute_pnl(
                r["direction"], r["entry_type"], float(r["entry_price"]), float(r["last_price"]),
                float(r["notional_usd"]), float(r["risk_usd"]), "TIME_STOP",
            )
            floating_usd += f_usd
            floating_r += f_r
            open_rows.append((r, f_usd, f_pct, f_r))
        else:
            pending_rows.append(r)

    total_equity = realized_equity + floating_usd
    total_pnl_usd = total_equity - init_bal
    total_pnl_pct = (total_pnl_usd / init_bal * 100.0) if init_bal > 0 else 0.0

    wins = [r for r in closed if float(r["realized_r"]) > 0]
    losses = [r for r in closed if float(r["realized_r"]) <= 0]
    wr = (len(wins) / len(closed) * 100.0) if closed else 0.0
    gw = sum(float(r["realized_pnl_usd"]) for r in wins)
    gl = abs(sum(float(r["realized_pnl_usd"]) for r in losses))
    pf = gw / gl if gl > 1e-9 else (99.0 if gw > 0 else 0.0)

    sep = "=" * 104
    sub = "-" * 104
    lines = [
        "\n" + sep,
        f" {title} | Avvio: {started} UTC | Rischio: {risk_pct:.2f}%/trade",
        sep,
        f" BILANCIO  -> Iniziale: {init_bal:,.2f} USDT | Realizzato: {realized_equity:,.2f} USDT ({realized_usd:+,.2f} / {realized_r:+.2f}R) | "
        f"Flottante: {floating_usd:+,.2f} USDT ({floating_r:+.2f}R)",
        f" TOTALE    -> Equity Live: {total_equity:,.2f} USDT | Profitto Netto: {total_pnl_usd:+,.2f} USDT ({total_pnl_pct:+.2f}%)",
        f" STATISTIC -> Chiusi: {len(closed)} (WR: {wr:.1f}%, PF: {pf:.2f}) | "
        f"Aperti: {len(open_rows)} | Limit pendenti: {len(pending_rows)} | Scaduti (no fill): {expired_cnt}",
    ]

    if open_rows:
        lines.append(sub)
        lines.append(" POSIZIONI APERTE:")
        lines.append(
            f" {'ID':>3} {'Simbolo':<9} {'Strategia':<22} {'Entry':>10} {'Prezzo':>10} "
            f"{'SL':>10} {'TP':>10} {'Noz.$':>8} {'uPnL $':>9} {'uPnL R':>7}"
        )
        lines.append(" " + "-" * 100)
        for r, f_usd, _, f_r in open_rows:
            lines.append(
                f" {r['id']:>3} {r['symbol']:<9} {r['strategy']:<22} {r['entry_price']:>10.5g} "
                f"{r['last_price']:>10.5g} {r['stop_loss']:>10.5g} {r['take_profit']:>10.5g} "
                f"{r['notional_usd']:>8.0f} {f_usd:>+9.2f} {f_r:>+6.2f}R"
            )

    if pending_rows:
        lines.append(sub)
        lines.append(" ORDINI LIMIT IN ATTESA DI FILL (TTL 30m):")
        for r in pending_rows:
            rem_min = max(0.0, (int(r["expires_at_ms"]) - _now_ms()) / 60000.0)
            lines.append(
                f"  #{r['id']} {r['symbol']} {r['strategy']} | LIMIT @ {r['entry_price']} "
                f"(prezzo attuale {r['last_price']}) | SL {r['stop_loss']} | TP {r['take_profit']} | scade tra {rem_min:.0f}m"
            )

    if closed:
        lines.append(sub)
        lines.append(" STORICO TRADE CHIUSI:")
        lines.append(
            f" {'ID':>3} {'Chiusura UTC':<19} {'Simbolo':<9} {'Strategia':<22} "
            f"{'Entry':>9} {'Exit':>9} {'Esito':<9} {'PnL $':>9} {'PnL R':>7}"
        )
        lines.append(" " + "-" * 100)
        for r in closed[-25:]:
            lines.append(
                f" {r['id']:>3} {_fmt_ts(r['closed_at_ms']):<19} {r['symbol']:<9} {r['strategy']:<22} "
                f"{r['entry_price']:>9.5g} {r['exit_price']:>9.5g} {r['exit_reason']:<9} "
                f"{r['realized_pnl_usd']:>+9.2f} {r['realized_r']:>+6.2f}R"
            )

    lines.append(sep)
    _log("\n".join(lines))


def _next_15m_scan_ts(now_sec: float) -> float:
    return ((int(now_sec) // 900) + 1) * 900 + 8.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Conto Demo Live (Paper Trader v4) per Crypto DSS su Bybit")
    parser.add_argument("symbols", nargs="*", default=DEFAULT_WATCHLIST, help="Watchlist da monitorare")
    parser.add_argument("--capital", type=float, default=10000.0, help="Capitale virtuale iniziale in USDT (default 10000)")
    parser.add_argument("--risk", type=float, default=1.0, help="Rischio %% del capitale per trade = 1R (default 1.0)")
    parser.add_argument("--max-leverage", type=float, default=5.0, help="Leva massima consentita per singolo trade (default 5.0)")
    parser.add_argument("--max-per-dir", type=int, default=2, help="Max posizioni simultanee per direzione (default 2)")
    parser.add_argument("--poll-sec", type=int, default=60, help="Frequenza controllo SL/TP/Fill su candele 1m (default 60s)")
    parser.add_argument("--hours", type=float, default=0.0, help="Durata automatica in ore (0 = infinito fino a Ctrl+C)")
    parser.add_argument("--report", action="store_true", help="Mostra solo l'estratto conto attuale senza avviare il loop")
    parser.add_argument("--reset", action="store_true", help="Azzera il conto demo e riparte dal capitale iniziale")
    args = parser.parse_args()

    symbols = [s.upper() for s in args.symbols]
    db = PaperAccountDB(DB_PATH)
    ran_loop = False

    try:
        if args.reset:
            db.reset(args.capital, args.risk, args.max_leverage)
            _log(f"[INFO] Conto demo azzerato: {args.capital:,.2f} USDT | rischio {args.risk:.2f}% | DB: {DB_PATH}")
        else:
            db.ensure_account(args.capital, args.risk, args.max_leverage)

        if args.report:
            try:
                _run_with_timeout(update_open_and_pending_orders, POLL_TIMEOUT_SEC, db)
            except Exception as exc:
                _log(f"[WARN] Impossibile aggiornare prezzi live: {exc}")
            print_account_report(db)
            return

        _enable_windows_daemon_guards()
        ran_loop = True

        _log("=" * 104)
        _log(
            f" AVVIO CONTO DEMO LIVE (v4) | Watchlist: {len(symbols)} coin | Cap: max {args.max_per_dir} per direzione | "
            f"Log: {LOG_PATH}"
        )
        _log(
            f" Protezioni attive: Anti-QuickEdit Windows, Anti-Sleep CPU, Watchdog rete ({SCAN_TIMEOUT_SEC:.0f}s). "
            f"Ctrl+C per chiudere."
        )
        _log("=" * 104)

        start_time = time.time()
        end_time = (start_time + args.hours * 3600.0) if args.hours > 0 else None
        next_scan_at = 0.0
        last_heartbeat = 0.0

        while True:
            now_sec = time.time()
            if end_time is not None and now_sec >= end_time:
                _log("\n[INFO] Durata impostata completata. Aggiornamento finale...")
                try:
                    _run_with_timeout(update_open_and_pending_orders, POLL_TIMEOUT_SEC, db)
                except Exception as exc:
                    _log(f"[WARN] Errore aggiornamento finale: {exc}")
                break

            now_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

            # 1. Aggiorna fill / SL / TP / Time-Stop su candele 1m (con watchdog)
            try:
                upd_events = _run_with_timeout(update_open_and_pending_orders, POLL_TIMEOUT_SEC, db)
                for ev in upd_events:
                    _log(f"[{now_str}] {ev}")
            except Exception as exc:
                _log(f"[{now_str}] [WARN] Errore/Timeout aggiornamento ordini 1m: {exc}")

            # 2. Scansione 15m della watchlist (con watchdog)
            if now_sec >= next_scan_at:
                try:
                    t0 = time.perf_counter()
                    scan_events, n_ok, n_open, diag_line = _run_with_timeout(
                        run_signal_scan_and_open,
                        SCAN_TIMEOUT_SEC,
                        db,
                        symbols,
                        args.max_per_dir,
                        args.risk,
                        args.max_leverage,
                    )
                    dt = time.perf_counter() - t0
                    _log(
                        f"\n[{now_str}] >>> SCANSIONE 15m COMPLETATA ({n_ok}/{len(symbols)} coin in {dt:.1f}s | nuovi ordini: {n_open})"
                    )
                    _log(f"[{now_str}]   {diag_line}")
                    for ev in scan_events:
                        _log(f"[{now_str}]   {ev}")
                    print_account_report(db, title=f"SNAPSHOT CONTO DEMO @ {now_str}")
                except Exception as exc:
                    _log(f"[{now_str}] [WARN] Errore/Timeout scansione 15m: {exc}")

                next_scan_at = _next_15m_scan_ts(time.time())
                next_utc = datetime.fromtimestamp(next_scan_at, tz=timezone.utc).strftime("%H:%M:%S UTC")
                _log(f"[{now_str}] Prossima scansione 15m alle {next_utc} (controllo 1m ogni {args.poll_sec}s)...")
                last_heartbeat = time.time()
            elif (now_sec - last_heartbeat) >= 300.0:
                rem_min = max(0.0, (next_scan_at - now_sec) / 60.0)
                active_cnt = len(db.get_active_trades())
                _log(f"[{now_str}] [ALIVE] Bot attivo | posizioni/ordini attivi: {active_cnt} | prossima scansione tra {rem_min:.1f}m")
                last_heartbeat = now_sec

            sleep_for = min(args.poll_sec, max(1.0, next_scan_at - time.time()))
            if end_time is not None:
                sleep_for = min(sleep_for, max(1.0, end_time - time.time()))
            time.sleep(sleep_for)

    except KeyboardInterrupt:
        _log("\n[INFO] Interruzione manuale ricevuta. Aggiornamento prezzi finali...")
        try:
            _run_with_timeout(update_open_and_pending_orders, POLL_TIMEOUT_SEC, db)
        except Exception:
            pass
    finally:
        if ran_loop:
            _restore_windows_power_state()
            print_account_report(db, title="REPORT FINALE SESSIONE DEMO (PAPER TRADER v4)")
        db.close()


if __name__ == "__main__":
    main()