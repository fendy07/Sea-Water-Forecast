"""
api.py
REST API (FastAPI) untuk prediksi tinggi muka air memakai model tersimpan di app/models/.

Jalankan dari root project:
    uvicorn api:app --app-dir app --port 8000
Dokumentasi interaktif: http://127.0.0.1:8000/docs

Model dimuat sekali saat server dinyalakan. Setelah melatih ulang, nyalakan ulang servernya.
API ini tidak punya autentikasi: jangan dibuka ke internet tanpa pengaman di depannya.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, NaiveDatetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core  # noqa: E402

MODEL_NAMES = ("LSTM", "GRU")
ModelName = Literal["LSTM", "GRU"]
# Sama dengan batas di aplikasi Streamlit
MAX_HOURS = 24 * 30
# Titik data dalam satu permintaan JSON                       
MAX_POINTS = 100_000                      
MAX_FILE_BYTES = 10 * 1024 * 1024
# Mencegah resample per jam menghabiskan memori
MAX_SPAN = pd.Timedelta(days=365 * 20)    

state: dict = {}
# Model Keras dipakai bergantian antar permintaan
predict_lock = threading.Lock()           


def load_state() -> dict:
    """Baca meta.json, model, dan metrik. Gagal di awal jika berkasnya tidak cocok."""
    meta_path = os.path.join(core.MODELS_DIR, "meta.json")
    if not os.path.exists(meta_path):
        raise RuntimeError(f"{meta_path} tidak ada. Jalankan `python train.py` terlebih dahulu.")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    shape = (int(meta["lookback"]), int(meta["horizon"]))

    models = {}
    for name in MODEL_NAMES:
        path = os.path.join(core.MODELS_DIR, f"model_{name.lower()}.keras")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            model = core.model_from_bytes(f.read())
        if (model.input_shape[1], model.output_shape[-1]) != shape:
            raise RuntimeError(f"{path} tidak cocok dengan meta.json (lookback, horizon = {shape}).")
        models[name] = model
    if not models:
        raise RuntimeError(f"Tidak ada model_lstm.keras atau model_gru.keras di {core.MODELS_DIR}.")

    metrics = {}
    metrics_path = os.path.join(core.MODELS_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
    return {"meta": meta, "models": models, "metrics": metrics,
            "scaler": core.MinMax.from_dict(meta["scaler"])}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.update(load_state())
    yield
    state.clear()


app = FastAPI(
    title="Sea Water Level Forecast API",
    description="Prediksi tinggi muka air laut Pantai Ancol Jakarta (per jam) dengan LSTM dan GRU.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    """Laporkan letak dan sebab kesalahan saja, tanpa mengulang data yang dikirim."""
    errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()[:20]]
    return JSONResponse(status_code=422, content={"detail": errors})


# ---------------------------------------------------------------------------
# Skema
# ---------------------------------------------------------------------------
class Point(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time: NaiveDatetime = Field(description="Waktu setempat tanpa zona waktu, mis. 2022-12-12T22:00:00")
    value: FiniteFloat | None = Field(description="Tinggi muka air laut; null jika tidak ada pengukuran")


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelName = "LSTM"
    hours: int = Field(72, ge=1, le=MAX_HOURS, description="Jumlah jam yang diprediksi")
    data: list[Point] = Field(min_length=1, max_length=MAX_POINTS,
                              description="Riwayat pengukuran; butuh minimal sepanjang lookback model")


class Prediction(BaseModel):
    time: datetime
    value: float


class ForecastResponse(BaseModel):
    model: ModelName
    value_column: str
    data_end: datetime = Field(description="Jam terakhir data input; prediksi dimulai sesudahnya")
    warnings: list[str]
    forecast: list[Prediction]


# ---------------------------------------------------------------------------
# Inti prediksi (dipakai endpoint JSON dan unggah file)
# ---------------------------------------------------------------------------
def run_forecast(df: pd.DataFrame, time_col: str, value_col: str, model_name: str, hours: int,
                 hour_col: str | None = None) -> ForecastResponse:
    meta, scaler = state["meta"], state["scaler"]
    model = state["models"].get(model_name)
    if model is None:
        raise HTTPException(404, f"Model {model_name} tidak tersedia di server.")
    lookback, horizon = int(meta["lookback"]), int(meta["horizon"])
    zero_as_missing = meta.get("zero_as_missing", True)

    try:
        # pengukuran asli (tanpa resample/isi), untuk memeriksa rentang waktu dan jam yang kosong
        observed, _ = core.build_series(df, time_col, value_col, hour_col=hour_col, resample_hourly=False,
                                        fill_method="drop", zero_as_missing=zero_as_missing)
        if observed.empty:
            raise HTTPException(422, "Tidak ada pasangan waktu dan nilai yang valid pada data.")
        if observed.index[-1] - observed.index[0] > MAX_SPAN:
            raise HTTPException(422, "Rentang waktu data lebih dari 20 tahun.")
        series, _ = core.build_series(df, time_col, value_col, hour_col=hour_col,
                                      zero_as_missing=zero_as_missing,
                                      max_gap_hours=meta.get("max_gap_hours", 24))
    except (ValueError, TypeError) as e:
        raise HTTPException(422, f"Praproses gagal: {e}") from e

    if len(series) < lookback:
        raise HTTPException(422, f"Butuh minimal {lookback} jam data; setelah praproses hanya "
                                 f"{len(series)} jam.")
    try:
        with predict_lock:
            forecast = core.forecast_future(model, series, scaler, lookback, horizon, hours)
    except ValueError as e:  # masih ada celah panjang di jendela terakhir
        raise HTTPException(422, str(e)) from e

    warnings = []
    window = series.iloc[-lookback:]
    filled = int((~window.index.isin(observed.index.floor("h"))).sum())
    if filled:
        warnings.append(f"{filled} dari {lookback} jam input terakhir kosong dan diisi dengan interpolasi.")
    scaled = scaler.transform(window.to_numpy())
    if scaled.min() < -0.5 or scaled.max() > 1.5:
        warnings.append(f"Nilai input jauh di luar rentang data latih ({scaler.data_min} s.d. "
                        f"{scaler.data_max}). Periksa satuan data.")

    return ForecastResponse(
        model=model_name,
        value_column=meta["value_col"],
        data_end=series.index[-1],
        warnings=warnings,
        forecast=[Prediction(time=t, value=round(float(v), 4)) for t, v in forecast.items()],
    )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "models": list(state["models"])}


@app.get("/models")
def models_info():
    meta = state["meta"]
    return {
        "models": list(state["models"]),
        "lookback_hours": meta["lookback"],
        "horizon_hours": meta["horizon"],
        "value_column": meta["value_col"],
        "training_range": meta["scaler"],
        "test_metrics": state["metrics"],
    }


@app.post("/forecast", response_model=ForecastResponse)
def forecast_from_json(req: ForecastRequest):
    """Prediksi dari riwayat pengukuran yang dikirim sebagai JSON."""
    df = pd.DataFrame({"time": [p.time for p in req.data], "value": [p.value for p in req.data]})
    return run_forecast(df, "time", "value", req.model, req.hours)


@app.post("/forecast/file", response_model=ForecastResponse)
def forecast_from_file(
    file: UploadFile = File(description="File .csv, .xlsx, atau .xls"),
    model: ModelName = Form("LSTM"),
    hours: int = Form(72, ge=1, le=MAX_HOURS),
    # default "" (bukan None) agar halaman /docs tidak mengisi kolom ini dengan teks contoh "string"
    sheet: str = Form("", description="Nama sheet Excel (kosongkan: sheet pertama)"),
    time_col: str = Form("", description="Kolom tanggal/waktu (kosongkan: ditebak)"),
    hour_col: str = Form("", description="Kolom jam, jika terpisah dari tanggal"),
    value_col: str = Form("", description="Kolom tinggi muka air (kosongkan: ditebak)"),
):
    """Prediksi setelah baris terakhir pada file yang diunggah."""
    name = file.filename or ""
    if not name.lower().endswith((".csv", ".xlsx", ".xls")):
        raise HTTPException(415, "Format file harus .csv, .xlsx, atau .xls.")
    raw = file.file.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(413, f"Ukuran file melebihi {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    try:
        df = core.read_table(raw, name, sheet or None)
    except Exception as e:  # file rusak, sheet tidak ada, dsb.
        raise HTTPException(422, f"Gagal membaca file: {e}") from e
    if df.empty:
        raise HTTPException(422, "File tidak berisi baris data.")
    df.columns = [str(c).strip() for c in df.columns]

    guessed_time, guessed_value = core.guess_columns(df)
    time_col = time_col or guessed_time
    trained_col = state["meta"]["value_col"]
    value_col = value_col or (trained_col if trained_col in df.columns else guessed_value)
    if time_col == core.TIME_NONE:
        raise HTTPException(422, f"Kolom waktu tidak ditemukan; isi time_col. Kolom: {list(df.columns)}")
    for col in (time_col, value_col, hour_col):
        if col and col not in df.columns:
            raise HTTPException(422, f"Kolom '{col}' tidak ada. Kolom: {list(df.columns)}")
    return run_forecast(df, time_col, value_col, model, hours, hour_col=hour_col or None)
