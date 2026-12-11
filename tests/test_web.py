"""Tests for the CN340 Stock Forecast Web API and UI."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.app import app  # noqa: E402

client = TestClient(app)


def test_index_serves_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "CN340 Stock Forecast" in res.text


def test_overview_endpoint():
    res = client.get("/api/overview")
    assert res.status_code == 200
    data = res.json()
    assert data["symbols"] == ["KBANK", "ADVANC"]
    assert "morning" in data["sessions"]
    assert "afternoon" in data["sessions"]
    assert len(data["snapshots"]) == 2
    assert "has_settrade" in data["env"]


def test_latest_and_history_endpoints():
    res_latest = client.get("/api/predictions/latest")
    assert res_latest.status_code == 200
    assert set(res_latest.json().keys()) == {"live", "dryrun", "draft"}

    res_hist = client.get("/api/history?mode=live")
    assert res_hist.status_code == 200
    assert res_hist.json()["mode"] == "live"


def test_market_bars_endpoint():
    res = client.get("/api/market-bars?symbol=KBANK&interval=60m&limit=20")
    assert res.status_code == 200
    data = res.json()
    assert data["symbol"] == "KBANK"
    assert len(data["bars"]) <= 20
    assert len(data["bars"]) > 0

    bad = client.get("/api/market-bars?symbol=INVALID&interval=60m")
    assert bad.status_code == 400


def test_health_endpoint_without_settrade():
    res = client.get("/api/health?check_settrade=false")
    assert res.status_code == 200
    data = res.json()
    assert "checks" in data
    assert any("โมเดล" in c["check"] for c in data["checks"])


def test_simulate_prediction_preview_does_not_write_live_log():
    live_log = ROOT / "outputs" / "logs" / "predictions.jsonl"
    before = live_log.exists()
    res = client.post(
        "/api/predict/simulate",
        json={"session": "morning", "date": "2026-11-13", "now": "2026-11-13 08:30", "fetch": False, "save_dryrun": False},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["predictions"]) == 2
    assert {p["symbol"] for p in data["predictions"]} == {"KBANK", "ADVANC"}
    for p in data["predictions"]:
        assert p["model_version"].startswith("E12-fd_lr")
        assert 0.0 < p["p_up"] < 1.0
    assert live_log.exists() == before

