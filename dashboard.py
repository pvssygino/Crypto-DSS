# dashboard.py
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse
import webbrowser

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "paper_trades.db"
LOG_PATH = BASE_DIR / "data" / "paper_trader.log"
BOT_SCRIPT = BASE_DIR / "paper_trader.py"

BYBIT_MAKER_FEE_PCT = 0.02
BYBIT_TAKER_FEE_PCT = 0.055
MARKET_SLIPPAGE_PCT = 0.015


def _now_ms() -> int:
    return int(time.time() * 1000)


def _fmt_ts(ms: int | None) -> str:
    if not ms:
        return "-"
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _compute_pnl(
    direction: str,
    entry_type: str,
    entry_price: float,
    exit_price: float,
    notional_usd: float,
    risk_usd: float,
    exit_reason: str,
) -> tuple[float, float, float]:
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


def _read_tail_lines(path: Path, max_lines: int = 120) -> list[str]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        return [ln.rstrip("\r\n") for ln in lines[-max_lines:]]
    except Exception:
        return []


def _parse_log_context(lines: list[str]) -> dict:
    ctx = {
        "last_scan_utc": "-",
        "scan_summary": "In attesa della prima scansione...",
        "regimes": "-",
        "vr_veto": "-",
        "snr_high": "-",
        "btc_macro": "-",
        "news_veto": "-",
        "top_alert": "nessuno",
        "next_scan_utc": "-",
        "last_report_final": False,
    }

    re_scan = re.compile(r"\[(\d{2}:\d{2}:\d{2} UTC)\]\s+>>>\s+SCANSIONE 15m COMPLETATA \((.+)\)")
    re_ctx = re.compile(
        r"Contesto -> Regimi\[([^\]]*)\]\s*\|\s*VR<0\.85\(veto\):\s*([^|]+)\|\s*"
        r"SNR>=0\.9:\s*([^|]+)\|\s*BTC Macro4H:\s*([^|]+)\|\s*"
        r"NewsVeto:\s*([^|]+)\|\s*Top Alert:\s*(.+)"
    )
    re_next = re.compile(r"Prossima scansione 15m alle (\d{2}:\d{2}:\d{2} UTC)")

    for ln in lines:
        m_scan = re_scan.search(ln)
        if m_scan:
            ctx["last_scan_utc"] = m_scan.group(1)
            ctx["scan_summary"] = m_scan.group(2).strip()
        m_ctx = re_ctx.search(ln)
        if m_ctx:
            ctx["regimes"] = m_ctx.group(1).strip()
            ctx["vr_veto"] = m_ctx.group(2).strip()
            ctx["snr_high"] = m_ctx.group(3).strip()
            ctx["btc_macro"] = m_ctx.group(4).strip()
            ctx["news_veto"] = m_ctx.group(5).strip()
            ctx["top_alert"] = m_ctx.group(6).strip()
        m_next = re_next.search(ln)
        if m_next:
            ctx["next_scan_utc"] = m_next.group(1)

    tail_text = "\n".join(lines[-20:])
    if "REPORT FINALE SESSIONE DEMO" in tail_text:
        ctx["last_report_final"] = True

    return ctx


class BotProcessManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    def is_managed_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def get_status(self, log_ctx: dict) -> dict:
        with self._lock:
            managed_alive = self._proc is not None and self._proc.poll() is None
            pid = self._proc.pid if managed_alive and self._proc is not None else None

        if managed_alive:
            return {
                "mode": "MANAGED",
                "running": True,
                "pid": pid,
                "label": f"BOT ATTIVO (PID {pid})",
            }

        # Controlla se esiste un'istanza esterna lanciata da terminale (heartbeat ogni 5m)
        if LOG_PATH.exists() and not log_ctx.get("last_report_final", False):
            age_sec = time.time() - LOG_PATH.stat().st_mtime
            if age_sec <= 360.0:
                return {
                    "mode": "EXTERNAL",
                    "running": True,
                    "pid": None,
                    "label": "BOT ATTIVO (TERMINALE ESTERNO)",
                }

        return {
            "mode": "STOPPED",
            "running": False,
            "pid": None,
            "label": "BOT FERMO",
        }

    def start(self, capital: float, risk: float, max_per_dir: int, reset: bool = False) -> tuple[bool, str]:
        lines = _read_tail_lines(LOG_PATH, 40)
        status = self.get_status(_parse_log_context(lines))
        if status["running"]:
            if status["mode"] == "EXTERNAL":
                return False, "Esiste gia un bot attivo da terminale esterno. Chiudilo prima di avviarlo da qui."
            return False, "Il bot e gia in esecuzione."

        if not BOT_SCRIPT.exists():
            return False, f"File non trovato: {BOT_SCRIPT}"

        cmd = [
            sys.executable,
            "-u",
            str(BOT_SCRIPT),
            "--capital",
            str(capital),
            "--risk",
            str(risk),
            "--max-per-dir",
            str(max_per_dir),
        ]
        if reset:
            cmd.append("--reset")

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        with self._lock:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                creationflags=creation_flags,
            )
            pid = self._proc.pid

        return True, f"Bot avviato correttamente (PID {pid}). Prima scansione in corso..."

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = None
                return False, "Nessun processo gestito dalla dashboard da fermare."
            proc = self._proc

        try:
            proc.terminate()
            proc.wait(timeout=6.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        finally:
            with self._lock:
                self._proc = None

        return True, "Bot fermato correttamente."


BOT_MANAGER = BotProcessManager()


def load_dashboard_state() -> dict:
    log_lines = _read_tail_lines(LOG_PATH, max_lines=160)
    log_ctx = _parse_log_context(log_lines)
    bot_status = BOT_MANAGER.get_status(log_ctx)

    state = {
        "server_time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "bot": bot_status,
        "context": log_ctx,
        "account": {
            "initial_balance": 10000.0,
            "risk_pct": 1.0,
            "max_leverage": 5.0,
            "started_utc": "-",
            "realized_equity": 10000.0,
            "realized_pnl_usd": 0.0,
            "realized_r": 0.0,
            "floating_pnl_usd": 0.0,
            "floating_r": 0.0,
            "total_equity": 10000.0,
            "total_pnl_usd": 0.0,
            "total_pnl_pct": 0.0,
            "closed_count": 0,
            "open_count": 0,
            "pending_count": 0,
            "expired_count": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "long_slots": 0,
            "short_slots": 0,
        },
        "open_trades": [],
        "pending_trades": [],
        "closed_trades": [],
        "equity_curve": [{"label": "Start", "r": 0.0, "equity": 10000.0}],
        "logs": log_lines[-70:],
        "db_found": DB_PATH.exists(),
    }

    if not DB_PATH.exists():
        return state

    conn = None
    try:
        db_uri = DB_PATH.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True, timeout=3.0)
        conn.row_factory = sqlite3.Row

        meta_rows = conn.execute("SELECT key, value FROM account_meta").fetchall()
        meta = {r["key"]: r["value"] for r in meta_rows}
        init_bal = float(meta.get("initial_balance", "10000.0"))
        risk_pct = float(meta.get("risk_pct", "1.0"))
        max_lev = float(meta.get("max_leverage", "5.0"))
        started = meta.get("started_utc", "-")[:19].replace("T", " ")

        all_trades = conn.execute("SELECT * FROM trades ORDER BY id ASC").fetchall()
    except Exception as exc:
        state["db_error"] = str(exc)
        return state
    finally:
        if conn is not None:
            conn.close()

    now_ms = _now_ms()
    open_list = []
    pending_list = []
    closed_list = []
    expired_cnt = 0
    long_slots = 0
    short_slots = 0
    floating_usd = 0.0
    floating_r = 0.0

    for r in all_trades:
        status = r["status"]
        if status == "EXPIRED":
            expired_cnt += 1
            continue

        if status == "OPEN":
            if r["direction"] == "LONG":
                long_slots += 1
            else:
                short_slots += 1

            entry = float(r["entry_price"])
            last_p = float(r["last_price"])
            sl = float(r["stop_loss"])
            tp = float(r["take_profit"])
            f_usd, f_pct, f_r = _compute_pnl(
                r["direction"], r["entry_type"], entry, last_p,
                float(r["notional_usd"]), float(r["risk_usd"]), "TIME_STOP",
            )
            floating_usd += f_usd
            floating_r += f_r

            # Barra visiva 0% = SL, 100% = TP
            if r["direction"] == "LONG":
                span = max(tp - sl, 1e-12)
                pos_pct = max(0.0, min(100.0, (last_p - sl) / span * 100.0))
                entry_pct = max(0.0, min(100.0, (entry - sl) / span * 100.0))
            else:
                span = max(sl - tp, 1e-12)
                pos_pct = max(0.0, min(100.0, (sl - last_p) / span * 100.0))
                entry_pct = max(0.0, min(100.0, (sl - entry) / span * 100.0))

            filled_ms = int(r["filled_at_ms"]) if r["filled_at_ms"] else int(r["created_at_ms"])
            held_h = max(0.0, (now_ms - filled_ms) / 3600000.0)

            open_list.append(
                {
                    "id": int(r["id"]),
                    "symbol": r["symbol"],
                    "strategy": r["strategy"],
                    "direction": r["direction"],
                    "entry_price": entry,
                    "last_price": last_p,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "rr_net": float(r["rr_net"]),
                    "notional_usd": float(r["notional_usd"]),
                    "risk_usd": float(r["risk_usd"]),
                    "upnl_usd": round(f_usd, 2),
                    "upnl_pct": round(f_pct, 2),
                    "upnl_r": round(f_r, 2),
                    "pos_pct": round(pos_pct, 1),
                    "entry_pct": round(entry_pct, 1),
                    "filled_utc": _fmt_ts(filled_ms),
                    "held_hours": round(held_h, 1),
                }
            )
            continue

        if status == "PENDING_FILL":
            if r["direction"] == "LONG":
                long_slots += 1
            else:
                short_slots += 1
            rem_min = max(0.0, (int(r["expires_at_ms"]) - now_ms) / 60000.0)
            pending_list.append(
                {
                    "id": int(r["id"]),
                    "symbol": r["symbol"],
                    "strategy": r["strategy"],
                    "direction": r["direction"],
                    "entry_price": float(r["entry_price"]),
                    "last_price": float(r["last_price"]),
                    "stop_loss": float(r["stop_loss"]),
                    "take_profit": float(r["take_profit"]),
                    "rr_net": float(r["rr_net"]),
                    "ev_r": float(r["ev_r_estimated"]),
                    "rem_min": round(rem_min, 1),
                }
            )
            continue

        if status == "CLOSED":
            closed_list.append(
                {
                    "id": int(r["id"]),
                    "closed_at_ms": int(r["closed_at_ms"] or 0),
                    "closed_utc": _fmt_ts(r["closed_at_ms"]),
                    "symbol": r["symbol"],
                    "strategy": r["strategy"],
                    "direction": r["direction"],
                    "entry_price": float(r["entry_price"]),
                    "exit_price": float(r["exit_price"] or r["last_price"]),
                    "exit_reason": r["exit_reason"] or "-",
                    "notional_usd": float(r["notional_usd"]),
                    "pnl_usd": round(float(r["realized_pnl_usd"]), 2),
                    "pnl_pct": round(float(r["realized_pnl_pct"]), 2),
                    "pnl_r": round(float(r["realized_r"]), 2),
                }
            )

    closed_list.sort(key=lambda x: x["closed_at_ms"])

    realized_usd = sum(t["pnl_usd"] for t in closed_list)
    realized_r = sum(t["pnl_r"] for t in closed_list)
    realized_equity = init_bal + realized_usd
    total_equity = realized_equity + floating_usd
    total_pnl_usd = total_equity - init_bal
    total_pnl_pct = (total_pnl_usd / init_bal * 100.0) if init_bal > 0 else 0.0

    wins = [t for t in closed_list if t["pnl_r"] > 0]
    losses = [t for t in closed_list if t["pnl_r"] <= 0]
    wr = (len(wins) / len(closed_list) * 100.0) if closed_list else 0.0
    gw = sum(t["pnl_usd"] for t in wins)
    gl = abs(sum(t["pnl_usd"] for t in losses))
    pf = (gw / gl) if gl > 1e-9 else (99.0 if gw > 0 else 0.0)

    # Curva equity + Max DD (in R)
    curve = [{"label": "Start", "r": 0.0, "equity": round(init_bal, 2), "is_live": False}]
    cum_r = 0.0
    cum_usd = 0.0
    peak_r = 0.0
    max_dd_r = 0.0
    for t in closed_list:
        cum_r += t["pnl_r"]
        cum_usd += t["pnl_usd"]
        peak_r = max(peak_r, cum_r)
        max_dd_r = max(max_dd_r, peak_r - cum_r)
        curve.append(
            {
                "label": f"#{t['id']} {t['symbol']}",
                "r": round(cum_r, 2),
                "equity": round(init_bal + cum_usd, 2),
                "is_live": False,
            }
        )
    if open_list:
        curve.append(
            {
                "label": "Live",
                "r": round(cum_r + floating_r, 2),
                "equity": round(total_equity, 2),
                "is_live": True,
            }
        )

    state["account"] = {
        "initial_balance": round(init_bal, 2),
        "risk_pct": round(risk_pct, 2),
        "max_leverage": round(max_lev, 2),
        "started_utc": started,
        "realized_equity": round(realized_equity, 2),
        "realized_pnl_usd": round(realized_usd, 2),
        "realized_r": round(realized_r, 2),
        "floating_pnl_usd": round(floating_usd, 2),
        "floating_r": round(floating_r, 2),
        "total_equity": round(total_equity, 2),
        "total_pnl_usd": round(total_pnl_usd, 2),
        "total_pnl_pct": round(total_pnl_pct, 2),
        "closed_count": len(closed_list),
        "open_count": len(open_list),
        "pending_count": len(pending_list),
        "expired_count": expired_cnt,
        "win_rate": round(wr, 1),
        "profit_factor": round(pf, 2),
        "max_dd_r": round(max_dd_r, 2),
        "long_slots": long_slots,
        "short_slots": short_slots,
    }
    state["open_trades"] = open_list
    state["pending_trades"] = pending_list
    state["closed_trades"] = list(reversed(closed_list))
    state["equity_curve"] = curve
    return state


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Crypto DSS v4 — Paper Trading Dashboard</title>
  <style>
    :root {
      --bg: #f4f6f9;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --green: #059669;
      --green-bg: #ecfdf5;
      --red: #dc2626;
      --red-bg: #fef2f2;
      --amber: #d97706;
      --amber-bg: #fffbeb;
      --blue: #2563eb;
      --blue-bg: #eff6ff;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: var(--sans);
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
      padding: 20px;
    }
    .container { max-width: 1320px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }

    /* Header */
    .topbar {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 20px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand h1 { font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }
    .brand .sub { font-size: 12px; color: var(--muted); }
    .status-pill {
      display: inline-flex; align-items: center; gap: 7px;
      padding: 5px 12px; border-radius: 999px;
      font-size: 12px; font-weight: 600;
    }
    .status-pill .dot { width: 8px; height: 8px; border-radius: 50%; }
    .status-online { background: var(--green-bg); color: var(--green); }
    .status-online .dot { background: var(--green); box-shadow: 0 0 0 3px rgba(5,150,105,0.2); }
    .status-ext { background: var(--blue-bg); color: var(--blue); }
    .status-ext .dot { background: var(--blue); box-shadow: 0 0 0 3px rgba(37,99,235,0.2); }
    .status-off { background: #f1f5f9; color: var(--muted); }
    .status-off .dot { background: #94a3b8; }

    .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .controls input {
      width: 82px; padding: 6px 8px; border: 1px solid var(--border);
      border-radius: 7px; font-family: var(--mono); font-size: 12px; color: var(--text);
    }
    .controls label { font-size: 11px; color: var(--muted); display: flex; align-items: center; gap: 4px; }
    button {
      border: 1px solid var(--border); background: var(--card); color: var(--text);
      padding: 7px 14px; border-radius: 8px; font-size: 12px; font-weight: 600;
      cursor: pointer; transition: all 0.15s ease;
    }
    button:hover:not(:disabled) { background: #f8fafc; border-color: #cbd5e1; }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-start { background: #0f172a; color: #fff; border-color: #0f172a; }
    .btn-start:hover:not(:disabled) { background: #1e293b; border-color: #1e293b; }
    .btn-stop { background: var(--red-bg); color: var(--red); border-color: #fecaca; }
    .btn-stop:hover:not(:disabled) { background: #fee2e2; }

    /* Banner toast */
    .toast {
      display: none; padding: 10px 14px; border-radius: 8px; font-size: 13px; font-weight: 500;
      border: 1px solid var(--border); background: var(--card);
    }
    .toast.show { display: block; }
    .toast.ok { background: var(--green-bg); color: var(--green); border-color: #a7f3d0; }
    .toast.err { background: var(--red-bg); color: var(--red); border-color: #fecaca; }

    /* KPI Grid */
    .kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
    @media (max-width: 1080px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 600px) { .kpi-grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 16px 18px;
    }
    .kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 600; }
    .kpi-value { font-family: var(--mono); font-size: 22px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-family: var(--mono); font-size: 12px; color: var(--muted); margin-top: 4px; }
    .pos { color: var(--green); }
    .neg { color: var(--red); }

    /* Context Strip */
    .context-strip {
      display: flex; flex-wrap: wrap; gap: 16px; align-items: center;
      font-size: 12px; padding: 12px 18px;
    }
    .ctx-item { display: flex; align-items: center; gap: 6px; }
    .ctx-k { color: var(--muted); font-weight: 600; }
    .ctx-v { font-family: var(--mono); font-weight: 600; color: var(--text); }

    /* Main Split */
    .two-col { display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; }
    @media (max-width: 1050px) { .two-col { grid-template-columns: 1fr; } }

    .section-head {
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 12px;
    }
    .section-head h2 { font-size: 14px; font-weight: 700; }
    .section-head .meta { font-size: 12px; color: var(--muted); font-family: var(--mono); }

    /* Tables */
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th {
      text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em;
      color: var(--muted); padding: 8px 10px; border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }
    td {
      padding: 10px; border-bottom: 1px solid #f1f5f9;
      font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap;
    }
    td.text-cell { font-family: var(--sans); }
    tr:last-child td { border-bottom: none; }
    .empty { color: var(--muted); font-size: 13px; padding: 18px 4px; text-align: center; }

    .badge {
      display: inline-block; padding: 2px 7px; border-radius: 5px;
      font-size: 11px; font-weight: 700; font-family: var(--mono);
    }
    .b-long { background: var(--green-bg); color: var(--green); }
    .b-short { background: var(--red-bg); color: var(--red); }
    .b-tp { background: var(--green-bg); color: var(--green); }
    .b-sl { background: var(--red-bg); color: var(--red); }
    .b-ts { background: var(--amber-bg); color: var(--amber); }

    /* Progress bar SL -> Entry -> TP */
    .sltp-bar {
      position: relative; width: 130px; height: 8px; border-radius: 999px;
      background: linear-gradient(90deg, #fecaca 0%, #e2e8f0 35%, #a7f3d0 100%);
    }
    .sltp-entry {
      position: absolute; top: -2px; width: 2px; height: 12px; background: #475569;
    }
    .sltp-dot {
      position: absolute; top: -3px; width: 14px; height: 14px; border-radius: 50%;
      background: #0f172a; border: 2px solid #fff; transform: translateX(-50%);
      box-shadow: 0 1px 3px rgba(0,0,0,0.3);
    }

    /* Equity SVG */
    .chart-box { width: 100%; height: 220px; }
    .chart-box svg { width: 100%; height: 100%; display: block; }

    /* Logs */
    .log-box {
      background: #0f172a; color: #cbd5e1; border-radius: 10px;
      padding: 12px 14px; font-family: var(--mono); font-size: 11.5px;
      height: 260px; overflow-y: auto; line-height: 1.55;
    }
    .log-line { white-space: pre-wrap; word-break: break-word; }
    .l-fill { color: #38bdf8; font-weight: 600; }
    .l-tp { color: #34d399; font-weight: 700; }
    .l-sl { color: #f87171; font-weight: 700; }
    .l-new { color: #fbbf24; font-weight: 600; }
    .l-warn { color: #fb923c; }
    .l-scan { color: #a5b4fc; font-weight: 600; }
  </style>
</head>
<body>
  <div class="container">
    <!-- Topbar -->
    <div class="topbar">
      <div class="brand">
        <div>
          <h1>Crypto DSS v4 — Conto Demo Live</h1>
          <div class="sub" id="subHeader">Caricamento dati...</div>
        </div>
        <span class="status-pill status-off" id="statusPill">
          <span class="dot"></span>
          <span id="statusText">CONNESSIONE...</span>
        </span>
      </div>
      <div class="controls">
        <label>Capitale $<input type="number" id="inCapital" value="10000" step="500" /></label>
        <label>Rischio %<input type="number" id="inRisk" value="1.0" step="0.25" style="width:62px" /></label>
        <label>Cap/Dir<input type="number" id="inCap" value="2" min="1" max="5" style="width:52px" /></label>
        <button class="btn-start" id="btnStart" onclick="startBot()">Avvia Bot</button>
        <button class="btn-stop" id="btnStop" onclick="stopBot()">Ferma Bot</button>
        <button onclick="refreshState()">Aggiorna</button>
      </div>
    </div>

    <div class="toast" id="toast"></div>

    <!-- KPI Cards -->
    <div class="kpi-grid">
      <div class="card">
        <div class="kpi-label">Equity Live</div>
        <div class="kpi-value" id="kpiEquity">-</div>
        <div class="kpi-sub" id="kpiTotalPnl">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">PnL Realizzato</div>
        <div class="kpi-value" id="kpiRealized">-</div>
        <div class="kpi-sub" id="kpiRealizedR">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">PnL Flottante</div>
        <div class="kpi-value" id="kpiFloating">-</div>
        <div class="kpi-sub" id="kpiFloatingR">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">Performance Chiusi</div>
        <div class="kpi-value" id="kpiWr">-</div>
        <div class="kpi-sub" id="kpiPf">-</div>
      </div>
      <div class="card">
        <div class="kpi-label">Esposizione &amp; DD</div>
        <div class="kpi-value" id="kpiSlots">-</div>
        <div class="kpi-sub" id="kpiDd">-</div>
      </div>
    </div>

    <!-- Market Context Bar -->
    <div class="card context-strip">
      <div class="ctx-item"><span class="ctx-k">Ultima scansione:</span><span class="ctx-v" id="ctxScan">-</span></div>
      <div class="ctx-item"><span class="ctx-k">Prossima:</span><span class="ctx-v" id="ctxNext">-</span></div>
      <div class="ctx-item"><span class="ctx-k">Regimi:</span><span class="ctx-v" id="ctxRegimes">-</span></div>
      <div class="ctx-item"><span class="ctx-k">Veto VR&lt;0.85:</span><span class="ctx-v" id="ctxVr">-</span></div>
      <div class="ctx-item"><span class="ctx-k">BTC Macro 4H:</span><span class="ctx-v" id="ctxBtc">-</span></div>
      <div class="ctx-item"><span class="ctx-k">News Veto:</span><span class="ctx-v" id="ctxNews">-</span></div>
      <div class="ctx-item"><span class="ctx-k">Top Alert:</span><span class="ctx-v" id="ctxAlert">-</span></div>
    </div>

    <!-- Open Positions + Equity Chart -->
    <div class="two-col">
      <div class="card">
        <div class="section-head">
          <h2>Posizioni Aperte &amp; Ordini Pendenti</h2>
          <span class="meta" id="openMeta">0 attive</span>
        </div>
        <div class="table-wrap" id="openWrap"></div>
        <div id="pendingWrap" style="margin-top: 12px;"></div>
      </div>

      <div class="card">
        <div class="section-head">
          <h2>Curva Equity (in R)</h2>
          <span class="meta" id="chartMeta">0 trade</span>
        </div>
        <div class="chart-box" id="equityChart"></div>
      </div>
    </div>

    <!-- Closed Trades -->
    <div class="card">
      <div class="section-head">
        <h2>Storico Trade Chiusi</h2>
        <span class="meta" id="closedMeta">0 chiusi</span>
      </div>
      <div class="table-wrap" id="closedWrap"></div>
    </div>

    <!-- Live Logs -->
    <div class="card">
      <div class="section-head">
        <h2>Log Live (data\paper_trader.log)</h2>
        <span class="meta" id="logMeta">auto-refresh 5s</span>
      </div>
      <div class="log-box" id="logBox"></div>
    </div>
  </div>

  <script>
    const fmtUsd = (v, sign = false) => {
      const n = Number(v || 0);
      const s = sign && n >= 0 ? "+" : "";
      return s + n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + " $";
    };
    const fmtR = (v) => {
      const n = Number(v || 0);
      return (n >= 0 ? "+" : "") + n.toFixed(2) + "R";
    };
    const fmtPrice = (v) => {
      const n = Number(v || 0);
      if (Math.abs(n) >= 1000) return n.toFixed(2);
      if (Math.abs(n) >= 1) return n.toFixed(4);
      return n.toFixed(5);
    };
    const clsSign = (v) => Number(v) > 0 ? "pos" : (Number(v) < 0 ? "neg" : "");

    function showToast(msg, ok = true) {
      const el = document.getElementById("toast");
      el.textContent = msg;
      el.className = "toast show " + (ok ? "ok" : "err");
      setTimeout(() => { el.className = "toast"; }, 5000);
    }

    async function startBot() {
      const payload = {
        capital: parseFloat(document.getElementById("inCapital").value || "10000"),
        risk: parseFloat(document.getElementById("inRisk").value || "1.0"),
        max_per_dir: parseInt(document.getElementById("inCap").value || "2", 10),
      };
      const resp = await fetch("/api/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      showToast(data.message, data.ok);
      refreshState();
    }

    async function stopBot() {
      const resp = await fetch("/api/stop", { method: "POST" });
      const data = await resp.json();
      showToast(data.message, data.ok);
      refreshState();
    }

    function renderEquityChart(points) {
      const box = document.getElementById("equityChart");
      if (!points || points.length < 2) {
        box.innerHTML = '<div class="empty" style="padding-top:80px;">La curva si popolera dopo il primo trade o con posizioni aperte.</div>';
        return;
      }
      const W = 500, H = 210, padL = 44, padR = 16, padT = 18, padB = 26;
      const vals = points.map(p => p.r);
      let minV = Math.min(0, ...vals);
      let maxV = Math.max(0, ...vals);
      if (maxV - minV < 0.5) { minV -= 0.5; maxV += 0.5; }
      const margin = (maxV - minV) * 0.15;
      minV -= margin; maxV += margin;

      const xPos = (i) => padL + (i / (points.length - 1)) * (W - padL - padR);
      const yPos = (v) => padT + ((maxV - v) / (maxV - minV)) * (H - padT - padB);
      const yZero = yPos(0);

      const realizedPts = points.filter(p => !p.is_live);
      const livePt = points.find(p => p.is_live);

      let poly = realizedPts.map((p, i) => `${xPos(i).toFixed(1)},${yPos(p.r).toFixed(1)}`).join(" ");
      let liveLine = "";
      if (livePt && realizedPts.length >= 1) {
        const i0 = realizedPts.length - 1;
        const i1 = points.length - 1;
        const col = livePt.r >= realizedPts[i0].r ? "#059669" : "#dc2626";
        liveLine = `<line x1="${xPos(i0).toFixed(1)}" y1="${yPos(realizedPts[i0].r).toFixed(1)}" x2="${xPos(i1).toFixed(1)}" y2="${yPos(livePt.r).toFixed(1)}" stroke="${col}" stroke-width="2" stroke-dasharray="4 3" />`;
      }

      const lastR = points[points.length - 1].r;
      const lineCol = lastR >= 0 ? "#059669" : "#dc2626";

      const dots = points.map((p, i) => {
        const c = p.is_live ? "#2563eb" : (p.r >= 0 ? "#059669" : "#dc2626");
        return `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(p.r).toFixed(1)}" r="${p.is_live ? 4.5 : 3.5}" fill="${c}"><title>${p.label}: ${fmtR(p.r)} (${fmtUsd(p.equity)})</title></circle>`;
      }).join("");

      box.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
          <line x1="${padL}" y1="${yZero.toFixed(1)}" x2="${W - padR}" y2="${yZero.toFixed(1)}" stroke="#cbd5e1" stroke-dasharray="3 3" stroke-width="1" />
          <text x="6" y="${(yZero + 4).toFixed(1)}" fill="#64748b" font-size="10" font-family="monospace">0.0R</text>
          <text x="6" y="${padT + 4}" fill="#64748b" font-size="10" font-family="monospace">${fmtR(maxV)}</text>
          <text x="6" y="${H - padB}" fill="#64748b" font-size="10" font-family="monospace">${fmtR(minV)}</text>
          <polyline fill="none" stroke="${lineCol}" stroke-width="2.2" points="${poly}" />
          ${liveLine}
          ${dots}
        </svg>`;
    }

    function escapeHtml(str) {
      return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function classifyLog(ln) {
      if (ln.includes("[CLOSE TP")) return "l-tp";
      if (ln.includes("[CLOSE SL")) return "l-sl";
      if (ln.includes("[FILL")) return "l-fill";
      if (ln.includes("[NEW ORDER")) return "l-new";
      if (ln.includes("10006") || ln.includes("[WARN]") || ln.includes("[SCAN ERR]")) return "l-warn";
      if (ln.includes("SCANSIONE 15m COMPLETATA")) return "l-scan";
      return "";
    }

    async function refreshState() {
      try {
        const resp = await fetch("/api/state", { cache: "no-store" });
        const d = await resp.json();
        const a = d.account;
        const b = d.bot;
        const c = d.context;

        document.getElementById("subHeader").textContent =
          `Avvio conto: ${a.started_utc} UTC | Rischio: ${a.risk_pct.toFixed(2)}%/trade | Aggiornato: ${d.server_time_utc}`;

        const pill = document.getElementById("statusPill");
        document.getElementById("statusText").textContent = b.label;
        pill.className = "status-pill " + (b.mode === "MANAGED" ? "status-online" : (b.mode === "EXTERNAL" ? "status-ext" : "status-off"));
        document.getElementById("btnStart").disabled = b.running;
        document.getElementById("btnStop").disabled = b.mode !== "MANAGED";

        // KPIs
        const kEq = document.getElementById("kpiEquity");
        kEq.textContent = fmtUsd(a.total_equity);
        const kTot = document.getElementById("kpiTotalPnl");
        kTot.textContent = `${fmtUsd(a.total_pnl_usd, true)} (${a.total_pnl_pct >= 0 ? "+" : ""}${a.total_pnl_pct.toFixed(2)}%)`;
        kTot.className = "kpi-sub " + clsSign(a.total_pnl_usd);

        const kReal = document.getElementById("kpiRealized");
        kReal.textContent = fmtUsd(a.realized_pnl_usd, true);
        kReal.className = "kpi-value " + clsSign(a.realized_pnl_usd);
        document.getElementById("kpiRealizedR").textContent = `${fmtR(a.realized_r)} | Saldo: ${fmtUsd(a.realized_equity)}`;

        const kFlt = document.getElementById("kpiFloating");
        kFlt.textContent = fmtUsd(a.floating_pnl_usd, true);
        kFlt.className = "kpi-value " + clsSign(a.floating_pnl_usd);
        document.getElementById("kpiFloatingR").textContent = `${fmtR(a.floating_r)} su ${a.open_count} aperte`;

        document.getElementById("kpiWr").textContent = `${a.win_rate.toFixed(1)}% WR`;
        document.getElementById("kpiPf").textContent = `PF ${a.profit_factor.toFixed(2)} | ${a.closed_count} chiusi / ${a.expired_count} scaduti`;

        document.getElementById("kpiSlots").textContent = `L:${a.long_slots}/2  S:${a.short_slots}/2`;
        document.getElementById("kpiDd").textContent = `Max DD realizzato: -${a.max_dd_r.toFixed(2)}R`;

        // Context
        document.getElementById("ctxScan").textContent = `${c.last_scan_utc} (${c.scan_summary})`;
        document.getElementById("ctxNext").textContent = c.next_scan_utc;
        document.getElementById("ctxRegimes").textContent = c.regimes;
        document.getElementById("ctxVr").textContent = c.vr_veto;
        document.getElementById("ctxBtc").textContent = c.btc_macro;
        document.getElementById("ctxNews").textContent = c.news_veto;
        document.getElementById("ctxAlert").textContent = c.top_alert;

        // Open Trades
        document.getElementById("openMeta").textContent = `${d.open_trades.length} aperte | ${d.pending_trades.length} limit`;
        const openWrap = document.getElementById("openWrap");
        if (d.open_trades.length === 0) {
          openWrap.innerHTML = '<div class="empty">Nessuna posizione aperta al momento (100% Cash).</div>';
        } else {
          let html = `<table><thead><tr>
            <th>ID</th><th>Simbolo</th><th>Lato</th><th>Entry</th><th>Live</th>
            <th>SL / TP</th><th>SL → TP</th><th>Noz.</th><th>uPnL</th><th>Durata</th>
          </tr></thead><tbody>`;
          for (const t of d.open_trades) {
            const dirCls = t.direction === "LONG" ? "b-long" : "b-short";
            html += `<tr>
              <td>#${t.id}</td>
              <td><strong>${t.symbol}</strong><div style="font-size:10px;color:#64748b">${t.strategy}</div></td>
              <td><span class="badge ${dirCls}">${t.direction}</span></td>
              <td>${fmtPrice(t.entry_price)}</td>
              <td><strong>${fmtPrice(t.last_price)}</strong></td>
              <td><span class="neg">${fmtPrice(t.stop_loss)}</span> / <span class="pos">${fmtPrice(t.take_profit)}</span></td>
              <td>
                <div class="sltp-bar" title="SL 0% -> TP 100% (ora ${t.pos_pct}%)">
                  <div class="sltp-entry" style="left:${t.entry_pct}%"></div>
                  <div class="sltp-dot" style="left:${t.pos_pct}%"></div>
                </div>
              </td>
              <td>$${t.notional_usd.toFixed(0)}</td>
              <td class="${clsSign(t.upnl_usd)}"><strong>${fmtUsd(t.upnl_usd, true)}</strong><div>${fmtR(t.upnl_r)}</div></td>
              <td>${t.held_hours.toFixed(1)}h / 12h</td>
            </tr>`;
          }
          html += "</tbody></table>";
          openWrap.innerHTML = html;
        }

        // Pending Limits
        const pendingWrap = document.getElementById("pendingWrap");
        if (d.pending_trades.length === 0) {
          pendingWrap.innerHTML = "";
        } else {
          let ph = `<div style="font-size:11px;font-weight:700;color:#64748b;text-transform:uppercase;margin-bottom:6px;">Ordini Limit in attesa di fill (TTL 30m)</div><table><tbody>`;
          for (const p of d.pending_trades) {
            ph += `<tr>
              <td>#${p.id} <strong>${p.symbol}</strong></td>
              <td>${p.strategy}</td>
              <td>LIMIT @ ${fmtPrice(p.entry_price)} (ora ${fmtPrice(p.last_price)})</td>
              <td>RR ${p.rr_net.toFixed(2)} | EV ${fmtR(p.ev_r)}</td>
              <td>scade tra ${p.rem_min.toFixed(0)}m</td>
            </tr>`;
          }
          ph += "</tbody></table>";
          pendingWrap.innerHTML = ph;
        }

        // Chart
        document.getElementById("chartMeta").textContent = `${a.closed_count} chiusi | netto ${fmtR(a.realized_r + a.floating_r)}`;
        renderEquityChart(d.equity_curve);

        // Closed Trades
        document.getElementById("closedMeta").textContent = `${d.closed_trades.length} chiusi`;
        const closedWrap = document.getElementById("closedWrap");
        if (d.closed_trades.length === 0) {
          closedWrap.innerHTML = '<div class="empty">Nessun trade chiuso finora.</div>';
        } else {
          let ch = `<table><thead><tr>
            <th>ID</th><th>Chiusura UTC</th><th>Simbolo</th><th>Strategia</th>
            <th>Entry</th><th>Exit</th><th>Esito</th><th>Noz.</th><th>PnL $</th><th>PnL R</th>
          </tr></thead><tbody>`;
          for (const t of d.closed_trades) {
            const bCls = t.exit_reason === "TP" ? "b-tp" : (t.exit_reason === "SL" ? "b-sl" : "b-ts");
            ch += `<tr>
              <td>#${t.id}</td>
              <td>${t.closed_utc}</td>
              <td><strong>${t.symbol}</strong></td>
              <td>${t.strategy}</td>
              <td>${fmtPrice(t.entry_price)}</td>
              <td>${fmtPrice(t.exit_price)}</td>
              <td><span class="badge ${bCls}">${t.exit_reason}</span></td>
              <td>$${t.notional_usd.toFixed(0)}</td>
              <td class="${clsSign(t.pnl_usd)}"><strong>${fmtUsd(t.pnl_usd, true)}</strong></td>
              <td class="${clsSign(t.pnl_r)}"><strong>${fmtR(t.pnl_r)}</strong></td>
            </tr>`;
          }
          ch += "</tbody></table>";
          closedWrap.innerHTML = ch;
        }

        // Logs
        const logBox = document.getElementById("logBox");
        const wasAtBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 40;
        logBox.innerHTML = d.logs.map(ln => `<div class="log-line ${classifyLog(ln)}">${escapeHtml(ln)}</div>`).join("");
        if (wasAtBottom || !logBox.dataset.init) {
          logBox.scrollTop = logBox.scrollHeight;
          logBox.dataset.init = "1";
        }
      } catch (err) {
        console.error(err);
      }
    }

    refreshState();
    setInterval(refreshState, 5000);
  </script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # Silenzia i log HTTP ripetitivi nel terminale

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            self._send_html(HTML_PAGE)
            return
        if path == "/api/state":
            self._send_json(load_dashboard_state())
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}

        if path == "/api/start":
            capital = float(body.get("capital", 10000.0))
            risk = float(body.get("risk", 1.0))
            max_per_dir = int(body.get("max_per_dir", 2))
            reset = bool(body.get("reset", False))
            ok, msg = BOT_MANAGER.start(capital=capital, risk=risk, max_per_dir=max_per_dir, reset=reset)
            self._send_json({"ok": ok, "message": msg})
            return

        if path == "/api/stop":
            ok, msg = BOT_MANAGER.stop()
            self._send_json({"ok": ok, "message": msg})
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interfaccia Grafica Locale per Crypto DSS Paper Trader v4")
    parser.add_argument("--host", default="127.0.0.1", help="Indirizzo di ascolto (usa 0.0.0.0 per vederla da smartphone in Wi-Fi)")
    parser.add_argument("--port", type=int, default=8501, help="Porta locale (default 8501)")
    parser.add_argument("--no-browser", action="store_true", help="Non aprire automaticamente il browser")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://127.0.0.1:{args.port}"
    print("=" * 80)
    print(f" CRYPTO DSS v4 DASHBOARD AVVIATA -> {url}")
    print(" Legge data\\paper_trades.db in sola lettura (sicura anche con bot gia aperto).")
    print(" Premi Ctrl+C per chiudere la dashboard.")
    print("=" * 80)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nChiusura dashboard...")
    finally:
        if BOT_MANAGER.is_managed_running():
            BOT_MANAGER.stop()
        server.server_close()


if __name__ == "__main__":
    main()