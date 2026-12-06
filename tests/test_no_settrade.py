"""โหมดไม่มีรหัส / ไม่มีข้อมูล Settrade: ใช้ yfinance อย่างเดียว · เมื่อมีข้อมูล Settrade ต้องได้ผลเดิม"""
import importlib.util
import shutil
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

from forecast.config import OUTPUT_DIR, RAW_DIR, ROOT, load_rules
from forecast.features.cn340 import load_daily
from forecast.labels.make_labels import daily_closes
from forecast.live.daily_check import daily_checks

RULES = load_rules()
YF = RAW_DIR / "yfinance"
MODELS = (OUTPUT_DIR / "models" / "R4ATC" / "E12" / "fd_lr" / "KBANK_morning.pkl").exists()
HAS_YF = all((YF / f"{s}_{iv}.csv").exists() for s in RULES["symbols"] for iv in ("1d", "60m"))


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"]).to_csv(path, index=False)


def test_with_settrade_daily_is_unchanged(tmp_path):
    """(ข) มีไฟล์ Settrade: Settrade ทุกแถว + yfinance เฉพาะวันก่อนวันแรกของ Settrade (รวมแถว volume 0 แบบเดิม)"""
    _write(tmp_path / "yfinance" / "KBANK_1d.csv", [("2024-01-02", 10, 11, 9, 10, 100), ("2024-01-03", 10, 10, 10, 10, 0),
                                                     ("2024-01-04", 11, 12, 10, 11, 100), ("2024-01-05", 99, 99, 99, 99, 9)])
    _write(tmp_path / "settrade" / "KBANK_1d.csv", [("2024-01-04", 12, 13, 11, 12, 200), ("2024-01-05", 13, 14, 12, 13, 200)])
    d = load_daily("KBANK", tmp_path)
    assert d["timestamp"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    assert d["close"].tolist() == [10, 10, 12, 13]                  # วันที่ Settrade มีใช้ Settrade · วัน volume 0 ก่อนหน้ายังอยู่
    assert daily_closes("KBANK", tmp_path).tolist() == [12.0, 13.0]
    assert daily_checks(tmp_path, "KBANK") == [("settrade", "1d"), ("yfinance", "60m")]


def test_without_settrade_uses_yfinance_daily(tmp_path):
    """ไม่มีไฟล์ Settrade: yfinance 1d ทั้งช่วง ตัดวันที่ volume 0 · ตรวจความครบด้วย yfinance 1d แทน"""
    _write(tmp_path / "yfinance" / "KBANK_1d.csv", [("2024-01-02", 10, 11, 9, 10, 100), ("2024-01-03", 10, 10, 10, 10, 0),
                                                     ("2024-01-04", 11, 12, 10, 11, 100)])
    d = load_daily("KBANK", tmp_path)
    assert d["timestamp"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-02", "2024-01-04"]
    assert daily_closes("KBANK", tmp_path).tolist() == [10.0, 11.0]
    assert daily_checks(tmp_path, "KBANK") == [("yfinance", "1d"), ("yfinance", "60m")]
    assert daily_closes("ADVANC", tmp_path) is None                 # ไม่มีทั้งสองแหล่ง


@pytest.mark.skipif(not (MODELS and HAS_YF), reason="ต้องมีโมเดลที่ล็อกและข้อมูล yfinance ใน repo")
def test_locked_morning_model_runs_on_yfinance_only(tmp_path):
    """(ก) ไม่มีไฟล์ Settrade + มี yfinance → ได้คอลัมน์ fd_* และโมเดล E12/fd_lr ทำนายได้โดยไม่ตกไปทางสำรอง"""
    from forecast.live.predict import predict_session
    for s in RULES["symbols"]:
        for f in YF.glob(f"{s}_*.csv"):
            (tmp_path / "yfinance").mkdir(exist_ok=True)
            shutil.copy2(f, tmp_path / "yfinance" / f.name)
    records, _ = predict_session("morning", "2026-11-13", RULES, now="2026-11-13 08:30", data_root=tmp_path)
    assert len(records) == len(RULES["symbols"])
    for r in records:
        assert r.model_version.startswith("E12-fd_lr"), r.model_version
        assert not r.fallback_reason, r.fallback_reason
        assert r.reference_source == "yfinance 1d close"
        assert np.isfinite(r.p_up) and 0 < r.p_up < 1


def _predict_live(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))   # 05_predict_live.py import _setup จาก scripts/
    spec = importlib.util.spec_from_file_location("predict_live", ROOT / "scripts" / "05_predict_live.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_no_credentials_never_connects_or_waits(monkeypatch, tmp_path, capsys):
    """(ค) ไม่มีรหัส: ไม่เรียก connect(), ไม่ sleep, ไม่วนดึงซ้ำ และพิมพ์ข้อความเดียวว่าใช้ yfinance อย่างเดียว"""
    import forecast.data.settrade as st
    m = _predict_live(monkeypatch)
    monkeypatch.setattr(st, "has_credentials", lambda *a, **k: False)
    monkeypatch.setattr(st, "connect", lambda *a, **k: pytest.fail("ห้าม login Settrade เมื่อไม่มีรหัส"))
    monkeypatch.setattr(m.time, "sleep", lambda *a: pytest.fail("ห้ามรอเมื่อไม่มีรหัส"))
    monkeypatch.setattr(m, "_yf", lambda *a, **k: pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"]))
    monkeypatch.setattr(m, "merge_into_raw", lambda path, df: (0, None))      # ไม่เขียนไฟล์ข้อมูลจริง
    monkeypatch.setattr(m, "OUTPUT_DIR", tmp_path)
    m._HAS_SETTRADE = None
    m.fetch_today(RULES)
    m.fetch_prev_day(RULES, pd.Timestamp("2027-01-04"))
    args = Namespace(data_root=None, no_fetch=False)
    m.ensure_daily(RULES, args, pd.Timestamp("2027-01-05"), "morning")   # ข้อมูลของวันทำการก่อนไม่มี → ไม่วนรอ
    out = capsys.readouterr().out
    assert out.count("ไม่มีรหัส Settrade") == 1
    assert "settrade" not in out.split("ไม่มีรหัส Settrade")[1].split("\n", 1)[1].lower().replace("settrade 1d", "")
