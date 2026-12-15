"""Service layer bridging the FastAPI web server with src/forecast."""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from forecast.config import (  # noqa: E402
    INTERVAL_MIN,
    OUTPUT_DIR,
    RAW_DIR,
    load_rules,
    raw_source_dir,
    session_times,
)
from forecast.data.io import drop_unfinished, load_bars, merge_into_raw, raw_path  # noqa: E402
from forecast.data.settrade import ENV_KEYS, has_credentials  # noqa: E402
from forecast.data.yfinance_src import fetch as yf_fetch  # noqa: E402
from forecast.evaluation.metrics import summarize  # noqa: E402
from forecast.labels.make_labels import labels_for  # noqa: E402
from forecast.live.daily_check import is_trading_day, market_holidays, next_trading_day, prev_trading_day  # noqa: E402
from forecast.live.log_schema import append_log, read_logs  # noqa: E402
from forecast.live.notify import KEYS as NOTIFY_KEYS  # noqa: E402
from forecast.live.predict import predict_session  # noqa: E402
from forecast.live.ready import run_checks  # noqa: E402
from forecast.live.slots import direction_spec, direction_target, live_specs, price_specs, show_direction  # noqa: E402
from forecast.runtime import read_env  # noqa: E402

SESSION_TH = {"morning": "เช้า", "afternoon": "บ่าย"}
VALID_INTERVALS = ("1m", "5m", "15m", "30m", "60m", "1d")

# Single lock guards file writes, Settrade sessions, and prediction runs that touch disk.
_OP_LOCK = threading.Lock()


def ensure_bangkok_tz() -> None:
    """Set process timezone to Asia/Bangkok if POSIX tzset is available."""
    if hasattr(time, "tzset"):
        os.environ["TZ"] = "Asia/Bangkok"
        time.tzset()


def clean_value(v: Any) -> Any:
    """Convert numpy/pandas values and non-finite floats into JSON-safe Python objects."""
    if v is None:
        return None
    if isinstance(v, (pd.Timestamp, datetime)):
        return None if pd.isna(v) else v.isoformat()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, dict):
        return {str(k): clean_value(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean_value(x) for x in v]
    if pd.isna(v):
        return None
    return v


def _now_bkk(rules: dict) -> pd.Timestamp:
    return pd.Timestamp.now(tz=rules["timezone"]).tz_localize(None)


def _env_status() -> dict[str, bool]:
    st_env = read_env(ENV_KEYS)
    nt_env = read_env(NOTIFY_KEYS)
    return {
        "has_settrade": all(bool(st_env.get(k)) for k in ENV_KEYS),
        "has_telegram": bool(nt_env.get("NOTIFY_TELEGRAM_BOT_TOKEN") and nt_env.get("NOTIFY_TELEGRAM_CHAT_ID")),
        "has_discord": bool(nt_env.get("NOTIFY_DISCORD_WEBHOOK")),
        "has_slack": bool(nt_env.get("NOTIFY_SLACK_WEBHOOK")),
    }


def _symbol_snapshot(sym: str, rules: dict) -> dict[str, Any]:
    snap: dict[str, Any] = {"symbol": sym, "sources": {}}
    for src in ("settrade", "yfinance"):
        sdir = raw_source_dir(rules, src)
        src_info: dict[str, Any] = {}
        for iv in ("1d", "60m", "1m"):
            p = raw_path(sym, rules, sdir, iv)
            if not p.exists():
                continue
            try:
                df = pd.read_csv(p)
                if df.empty:
                    continue
                last = df.sort_values("timestamp").iloc[-1]
                src_info[iv] = {
                    "rows": int(len(df)),
                    "last_timestamp": str(last["timestamp"]),
                    "last_close": clean_value(last["close"]),
                    "last_volume": clean_value(last.get("volume")),
                }
            except Exception as e:
                src_info[iv] = {"error": type(e).__name__}
        if src_info:
            snap["sources"][src] = src_info

    # Pick most recent known close for headline display
    pref = snap["sources"].get("settrade", {}).get("1d") or snap["sources"].get("yfinance", {}).get("60m") or snap["sources"].get("yfinance", {}).get("1d")
    snap["latest_close"] = pref.get("last_close") if pref else None
    snap["latest_timestamp"] = pref.get("last_timestamp") if pref else None
    return snap


def get_overview() -> dict[str, Any]:
    """Return system configuration, market snapshots, model slots, and log counts."""
    rules = load_rules()
    now = _now_bkk(rules)
    today = now.normalize()
    trading_today = bool(is_trading_day(today))
    next_td = next_trading_day(today) if not trading_today else today
    prev_td = prev_trading_day(today)

    slots = {}
    for sess in rules["sessions"]:
        eq_s, up_s = price_specs(rules, sess)
        slots[sess] = {
            "session_th": SESSION_TH.get(sess, sess),
            "cutoff": rules["sessions"][sess]["cutoff"],
            "submit_deadline": rules["sessions"][sess]["submit_deadline"],
            "start_time": rules["sessions"][sess]["start_time"],
            "end_time": rules["sessions"][sess]["end_time"],
            "direction_target": direction_target(rules, sess),
            "direction_model": direction_spec(rules, sess),
            "price_models": {"eq": eq_s, "up": up_s},
        }

    live_log = vm_log_path()
    dry_log = OUTPUT_DIR / "logs" / "dryrun" / "predictions.jsonl"
    live_rows = read_logs(live_log) if live_log.exists() else []
    dry_rows = read_logs(dry_log) if dry_log.exists() else []

    return clean_value({
        "now_bangkok": now.strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": rules["timezone"],
        "is_trading_day": trading_today,
        "prev_trading_day": prev_td.strftime("%Y-%m-%d"),
        "target_trading_day": next_td.strftime("%Y-%m-%d"),
        "symbols": rules["symbols"],
        "snapshots": [_symbol_snapshot(s, rules) for s in rules["symbols"]],
        "sessions": slots,
        "locked_models_count": len(live_specs(rules)),
        "env": _env_status(),
        "counts": {
            "live_predictions": len(live_rows),
            "dryrun_predictions": len(dry_rows),
        },
        "disclaimer": "งานวิชาการ CN340 — ไม่ใช่คำแนะนำการลงทุน",
    })


def vm_log_path() -> Path:
    """VM live log: local full copy (gitignored) if present, else the public copy in results/."""
    full = OUTPUT_DIR / "vm_final" / "outputs" / "logs" / "predictions.jsonl"
    return full if full.exists() else ROOT / "results" / "live_vm" / "predictions_public.jsonl"


def _format_prediction_record(rec: dict) -> dict[str, Any]:
    out = dict(rec)
    if out.get("reference_price") is None:
        # Public VM log drops reference_price; it equals the q50 price / exp(q50 log-return).
        pq, zq = out.get("price_quantiles") or {}, out.get("z_quantiles") or {}
        if pq.get("q50") is not None and zq.get("q50") is not None:
            out["reference_price"] = float(pq["q50"]) / math.exp(float(zq["q50"]))
    out["direction_display"] = show_direction(rec.get("direction", ""))
    out["session_th"] = SESSION_TH.get(rec.get("session", ""), rec.get("session", ""))
    return clean_value(out)


def get_latest_predictions() -> dict[str, Any]:
    """Return the latest VM submission, the most recent dryrun run, and the latest morning draft."""
    def latest_from_jsonl(path: Path, by_run_time: bool = False) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows = read_logs(path)
        if not rows:
            return []
        df = pd.DataFrame(rows)
        # VM log: latest target date. Dryrun: the run made most recently (e.g. a just-simulated past date).
        order = ["generated_at"] if by_run_time else ["date", "generated_at"]
        latest_key = df.sort_values(order).iloc[-1]
        sub = df[(df["date"] == latest_key["date"]) & (df["session"] == latest_key["session"])]
        sub = sub.sort_values("generated_at").drop_duplicates("symbol", keep="last")
        return [_format_prediction_record(r) for r in sub.to_dict("records")]

    draft_dir = OUTPUT_DIR / "predictions" / "draft"
    drafts: list[dict[str, Any]] = []
    if draft_dir.exists():
        jsonl_files = sorted(draft_dir.glob("*_morning.jsonl"))
        if jsonl_files:
            drafts = [_format_prediction_record(r) for r in read_logs(jsonl_files[-1])]

    return {
        "vm": latest_from_jsonl(vm_log_path()),
        "dryrun": latest_from_jsonl(OUTPUT_DIR / "logs" / "dryrun" / "predictions.jsonl", by_run_time=True),
        "draft": drafts,
    }


def _score_labels(sym: str, rules: dict) -> pd.DataFrame:
    main = labels_for(load_bars(sym, rules), rules, rules["data"]["interval"])
    try:
        m1 = labels_for(load_bars(sym, rules, raw_source_dir(rules, "settrade"), "1m"), rules, "1m")
    except FileNotFoundError:
        return main
    keys = ["date", "symbol", "session"]
    rest = main.merge(m1[keys], on=keys, how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
    return pd.concat([m1, rest], ignore_index=True)


def get_history(mode: str = "live", limit: int = 100) -> dict[str, Any]:
    """Return prediction history joined with actual outcomes and aggregate evaluation metrics."""
    rules = load_rules()
    log_paths = {
        "live": OUTPUT_DIR / "logs" / "predictions.jsonl",
        "dryrun": OUTPUT_DIR / "logs" / "dryrun" / "predictions.jsonl",
        "vm": vm_log_path(),
    }
    log_path = log_paths.get(mode, log_paths["live"])
    if not log_path.exists():
        return {"mode": mode, "total": 0, "scored": 0, "summary": [], "records": [],
                "missing_path": Path(os.path.relpath(log_path, ROOT)).as_posix()}

    raw_rows = read_logs(log_path)
    if not raw_rows:
        return {"mode": mode, "total": 0, "scored": 0, "summary": [], "records": []}

    logs = pd.DataFrame(raw_rows)
    logs = logs.sort_values("generated_at").drop_duplicates(["date", "symbol", "session"], keep="first")
    # Drop predictions made on market holidays (e.g. the VM's older calendar.csv still ran on 7/10 Dec 2026).
    holidays = {str(d.date()) for d in market_holidays()}
    logs = logs[~logs["date"].isin(holidays)]
    if logs.empty:
        return {"mode": mode, "total": 0, "scored": 0, "summary": [], "records": []}
    logs["date_dt"] = pd.to_datetime(logs["date"]).dt.tz_localize(rules["timezone"])
    zq = pd.json_normalize(logs["z_quantiles"]).set_index(logs.index)

    preds = logs[["date_dt", "symbol", "session", "p_up", "model_version", "fallback_reason"]].rename(
        columns={"date_dt": "date"}
    ).join(zq)
    preds["answer"] = logs["direction"].map({"ขึ้น": 1, "ลง": -1, "ไม่ขึ้น": -1, "เท่าเดิม": 0})
    if "reference_price" in logs:
        preds["p_ref"] = logs["reference_price"]
    else:
        # Public VM log: reference_price removed; recover it from the q50 price and q50 log-return.
        pq50 = logs["price_quantiles"].map(lambda q: q.get("q50") if isinstance(q, dict) else np.nan)
        preds["p_ref"] = pq50 / np.exp(zq["q50"])
    preds["point_price"] = logs["point_price"]

    labels = pd.concat([_score_labels(s, rules) for s in rules["symbols"]], ignore_index=True)
    scored = preds.merge(labels[["date", "symbol", "session", "p_start", "p_end", "r", "direction", "up"]],
                         on=["date", "symbol", "session"], how="left")
    scored["z"] = np.log(scored["p_end"] / scored["p_ref"])

    done = scored[scored["up"].notna()]
    summary_rows: list[dict[str, Any]] = []
    if len(done):
        s_df = summarize(done, rules["quantiles"])
        summary_rows = clean_value(s_df.to_dict("records"))

    # Merge actual outcomes back into display records
    actual_map = {
        (str(r["date"].date()), r["symbol"], r["session"]): r
        for _, r in scored.iterrows()
    }
    records_out = []
    for rec in logs.sort_values(["date", "session", "symbol"], ascending=[False, True, True]).head(limit).to_dict("records"):
        fmt = _format_prediction_record(rec)
        act = actual_map.get((rec["date"], rec["symbol"], rec["session"]))
        if act is not None and pd.notna(act.get("p_end")):
            actual_dir_num = act.get("direction")
            actual_dir_th = "ขึ้น" if actual_dir_num == 1 else "เท่าเดิม" if actual_dir_num == 0 else "ลง"
            pred_dir_th = fmt["direction_display"]
            is_correct_un = (pred_dir_th == "ขึ้น") == (actual_dir_num == 1)
            fmt["actual"] = clean_value({
                "p_start": act.get("p_start"),
                "p_end": act.get("p_end"),
                "direction": actual_dir_th,
                "correct_up_notup": is_correct_un,
                "error_baht": float(act["p_end"]) - float(rec["point_price"]) if rec.get("point_price") is not None else None,
            })
        else:
            fmt["actual"] = None
        fmt.pop("date_dt", None)
        records_out.append(fmt)

    return clean_value({
        "mode": mode,
        "total": int(len(scored)),
        "scored": int(len(done)),
        "summary": summary_rows,
        "records": records_out,
    })


def get_market_bars(symbol: str, interval: str = "60m", limit: int = 120) -> dict[str, Any]:
    """Return recent OHLCV bars for charting, preferring Settrade for 1d/1m/30m if present."""
    rules = load_rules()
    if symbol not in rules["symbols"]:
        raise ValueError(f"Unknown symbol: {symbol}")
    if interval not in VALID_INTERVALS:
        raise ValueError(f"Unsupported interval: {interval}")

    source_used = "yfinance"
    st_path = raw_path(symbol, rules, raw_source_dir(rules, "settrade"), interval)
    yf_path = raw_path(symbol, rules, raw_source_dir(rules, "yfinance"), interval)
    path = st_path if st_path.exists() else yf_path
    if st_path.exists():
        source_used = "settrade"
    if not path.exists():
        raise FileNotFoundError(f"No data file for {symbol} {interval}")

    df = pd.read_csv(path)
    df = df.sort_values("timestamp").tail(max(10, min(limit, 500)))
    bars = [
        {
            "timestamp": str(r["timestamp"]),
            "open": clean_value(r.get("open", r["close"])),
            "high": clean_value(r.get("high", r["close"])),
            "low": clean_value(r.get("low", r["close"])),
            "close": clean_value(r["close"]),
            "volume": clean_value(r.get("volume", 0)),
        }
        for _, r in df.iterrows()
    ]
    return {"symbol": symbol, "interval": interval, "source": source_used, "bars": bars}


def get_health(check_settrade: bool = False) -> dict[str, Any]:
    """Run system readiness checks safely (Settrade API check is opt-in to avoid kicking VM session)."""
    ensure_bangkok_tz()
    rules = load_rules()
    table, am, pm = run_checks(rules, settrade=check_settrade)
    checks = clean_value(table.to_dict("records"))
    n_fail = sum(1 for c in checks if c["status"] == "FAIL")
    n_warn = sum(1 for c in checks if c["status"] == "WARN")
    return {
        "ready": n_fail == 0,
        "n_fail": n_fail,
        "n_warn": n_warn,
        "morning_target": f"{am:%Y-%m-%d}",
        "afternoon_target": f"{pm:%Y-%m-%d}",
        "checks": checks,
    }


def _fetch_yfinance_internal(rules: dict, intervals: tuple[str, ...]) -> list[dict[str, Any]]:
    now = _now_bkk(rules)
    out = []
    for iv in intervals:
        period = "5d" if iv in ("60m", "1d") else "1d"
        for sym in rules["symbols"]:
            try:
                df = yf_fetch(sym, iv, rules, period=period)
                df = drop_unfinished(df, rules, now, INTERVAL_MIN[iv])
                path = raw_path(sym, rules, raw_source_dir(rules, "yfinance"), iv)
                added, diff = merge_into_raw(path, df)
                last_ts = str(df["timestamp"].max()) if len(df) else None
                out.append({"source": "yfinance", "symbol": sym, "interval": iv, "ok": True,
                            "added": int(added), "diff": int(diff), "last_timestamp": last_ts})
            except Exception as e:
                out.append({"source": "yfinance", "symbol": sym, "interval": iv, "ok": False,
                            "error": f"{type(e).__name__}: {str(e)[:120]}"})
    return out


def fetch_data(source: str = "yfinance", intervals: list[str] | None = None) -> dict[str, Any]:
    """Safely fetch missing bars with lock protection."""
    rules = load_rules()
    ivs = tuple(iv for iv in (intervals or ["1d", "60m", "1m"]) if iv in VALID_INTERVALS)
    if not ivs:
        raise ValueError("No valid intervals provided")

    with _OP_LOCK:
        results = []
        if source in ("yfinance", "all"):
            results.extend(_fetch_yfinance_internal(rules, ivs))
        if source in ("settrade", "all"):
            if not has_credentials():
                results.append({"source": "settrade", "ok": False, "error": "ไม่มีรหัส Settrade ใน .env"})
            else:
                from forecast.data.settrade import connect, fetch_day, fetch_latest
                now = _now_bkk(rules)
                market = connect()
                for iv in ivs:
                    for sym in rules["symbols"]:
                        try:
                            if iv == "1m":
                                df = fetch_day(market, sym, now.normalize(), rules)
                            else:
                                df = fetch_latest(market, sym, iv, rules, limit=10)
                            df = drop_unfinished(df, rules, now, INTERVAL_MIN[iv])
                            path = raw_path(sym, rules, raw_source_dir(rules, "settrade"), iv)
                            added, diff = merge_into_raw(path, df)
                            last_ts = str(df["timestamp"].max()) if len(df) else None
                            results.append({"source": "settrade", "symbol": sym, "interval": iv, "ok": True,
                                            "added": int(added), "diff": int(diff), "last_timestamp": last_ts})
                        except Exception as e:
                            results.append({"source": "settrade", "symbol": sym, "interval": iv, "ok": False,
                                            "error": f"{type(e).__name__}: {str(e)[:120]}"})
        return clean_value({"fetched_at": _now_bkk(rules).isoformat(), "results": results})


def simulate_prediction(
    session: str,
    date: str,
    now: str | None = None,
    fetch: bool = False,
    save_dryrun: bool = False,
) -> dict[str, Any]:
    """Run locked prediction models for (session, date) without touching live submission logs."""
    ensure_bangkok_tz()
    rules = load_rules()
    if session not in rules["sessions"]:
        raise ValueError(f"Invalid session: {session}")

    target_date = pd.Timestamp(date).normalize()
    cutoff_str = rules["sessions"][session]["cutoff"]
    now_str = now or f"{target_date:%Y-%m-%d} {cutoff_str}"

    with _OP_LOCK:
        fetch_results = _fetch_yfinance_internal(rules, ("1d", "60m", "1m")) if fetch else []
        records, shadows = predict_session(session, f"{target_date:%Y-%m-%d}", rules, now=now_str)

        if save_dryrun:
            dry_log = OUTPUT_DIR / "logs" / "dryrun" / "predictions.jsonl"
            dry_shadow = OUTPUT_DIR / "logs" / "dryrun" / "shadow_log.jsonl"
            for r in records:
                append_log(dry_log, r)
            for sh in shadows:
                append_log(dry_shadow, sh)

    return clean_value({
        "session": session,
        "session_th": SESSION_TH.get(session, session),
        "date": f"{target_date:%Y-%m-%d}",
        "now": now_str,
        "saved_dryrun": save_dryrun,
        "fetch_results": fetch_results,
        "predictions": [_format_prediction_record(asdict(r)) for r in records],
        "shadows": [asdict(s) for s in shadows],
    })


def get_backtest_summary() -> dict[str, Any]:
    """Load key locked-model evaluation tables from results/ if present."""
    fin_path = ROOT / "results" / "financial" / "metrics.csv"
    slots_path = ROOT / "results" / "decision_4slots.csv"
    out: dict[str, Any] = {"financial": [], "slots": []}
    if fin_path.exists():
        out["financial"] = clean_value(pd.read_csv(fin_path).to_dict("records"))
    if slots_path.exists():
        out["slots"] = clean_value(pd.read_csv(slots_path).to_dict("records"))
    return out

