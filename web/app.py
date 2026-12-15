"""FastAPI web application for CN340 KBANK & ADVANC Stock Forecast."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from web.service import (
    ensure_bangkok_tz,
    fetch_data,
    get_backtest_summary,
    get_health,
    get_history,
    get_latest_predictions,
    get_market_bars,
    get_overview,
    simulate_prediction,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_bangkok_tz()
    yield


app = FastAPI(
    title="CN340 KBANK & ADVANC Forecast Web",
    description="Web dashboard and replay simulator for locked stock direction & price models",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SimulateRequest(BaseModel):
    session: str = Field(..., pattern="^(morning|afternoon)$")
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    now: str | None = None
    fetch: bool = False
    save_dryrun: bool = False


class FetchRequest(BaseModel):
    source: str = Field(default="yfinance", pattern="^(yfinance|settrade|all)$")
    intervals: list[str] | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/overview")
def api_overview() -> dict:
    return get_overview()


@app.get("/api/predictions/latest")
def api_latest_predictions() -> dict:
    return get_latest_predictions()


@app.get("/api/history")
def api_history(
    mode: str = Query(default="live", pattern="^(live|dryrun|vm)$"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict:
    return get_history(mode=mode, limit=limit)


@app.get("/api/market-bars")
def api_market_bars(
    symbol: str = Query(...),
    interval: str = Query(default="60m"),
    limit: int = Query(default=120, ge=10, le=500),
) -> dict:
    try:
        return get_market_bars(symbol=symbol, interval=interval, limit=limit)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/health")
def api_health(check_settrade: bool = Query(default=False)) -> dict:
    return get_health(check_settrade=check_settrade)


@app.get("/api/backtest-summary")
def api_backtest_summary() -> dict:
    return get_backtest_summary()


@app.post("/api/predict/simulate")
def api_predict_simulate(req: SimulateRequest) -> dict:
    try:
        return simulate_prediction(
            session=req.session,
            date=req.date,
            now=req.now,
            fetch=req.fetch,
            save_dryrun=req.save_dryrun,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


@app.post("/api/data/fetch")
def api_data_fetch(req: FetchRequest) -> dict:
    try:
        return fetch_data(source=req.source, intervals=req.intervals)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")

