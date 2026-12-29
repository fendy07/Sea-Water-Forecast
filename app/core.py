"""
core.py
Fungsi inti untuk prediksi tinggi muka air (univariat, per jam) dengan LSTM/GRU.
Dipakai bersama oleh app.py (Streamlit) dan train.py (skrip pelatihan).

Alur:
  1. read_table      -> baca xlsx/xls/csv menjadi DataFrame
  2. build_series    -> gabung kolom waktu, urutkan, buang duplikat, resample per jam,
                        isi nilai hilang -> pd.Series ber-index waktu
  3. prepare_datasets-> split kronologis train/val/test, MinMax scaling (fit di train saja),
                        jendela (lookback -> horizon)
  4. build_model / train_model -> LSTM atau GRU dengan keluaran multi-step (Dense(horizon))
  5. evaluate        -> MAE, RMSE, MAPE, R2 pada skala asli
  6. forecast_future -> prediksi ke depan secara rekursif per blok horizon
"""
from __future__ import annotations

import io
import json
import os
import tempfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

TIME_NONE = "(tidak ada kolom waktu)"

# Lokasi folder project, dipakai bersama oleh app.py dan train.py
APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(APP_DIR, "models")
DATA_DIR = os.path.join(os.path.dirname(APP_DIR), "data")


def list_data_files() -> list[str]:
    """Nama file data di folder data/ (kosong jika folder tidak ada, mis. di Docker)."""
    if not os.path.isdir(DATA_DIR):
        return []
    return sorted(f for f in os.listdir(DATA_DIR)
                  if f.lower().endswith((".xlsx", ".xls", ".csv")) and not f.startswith("~$"))


# ---------------------------------------------------------------------------
# 1. Membaca data
# ---------------------------------------------------------------------------
def list_sheets(file_bytes: bytes, filename: str) -> list[str]:
    if filename.lower().endswith((".xlsx", ".xls")):
        return pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names
    return []


def read_table(file_bytes: bytes, filename: str, sheet: str | None = None) -> pd.DataFrame:
    """Baca CSV atau Excel dari bytes. CSV dicoba dengan pemisah , ; dan tab."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet or 0)
    # CSV: biarkan pandas menebak pemisah (engine python + sep=None)
    df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def guess_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Tebak kolom waktu dan kolom tinggi muka air dari nama kolom."""
    cols = list(df.columns)
    time_col = TIME_NONE
    for c in cols:
        lc = str(c).lower()
        if any(k in lc for k in ("date", "time", "tanggal", "waktu", "datetime", "timestamp")):
            time_col = c
            break
    value_col = None
    for c in cols:
        lc = str(c).lower()
        if "water" in lc or "level" in lc or "tinggi" in lc or "pasut" in lc:
            value_col = c
            break
    if value_col is None:
        numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        value_col = numeric[0] if numeric else cols[-1]
    return time_col, value_col


def to_numeric(s: pd.Series) -> pd.Series:
    """Ubah ke angka. Mendukung desimal koma ('1,23') dan teks kosong."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    s2 = s.astype(str).str.strip().str.replace(" ", "", regex=False)
    # jika ada koma tapi tidak ada titik -> anggap koma sebagai desimal
    has_comma = s2.str.contains(",", regex=False)
    has_dot = s2.str.contains(".", regex=False)
    s2 = s2.where(~(has_comma & ~has_dot), s2.str.replace(",", ".", regex=False))
    return pd.to_numeric(s2, errors="coerce")


# ---------------------------------------------------------------------------
# 2. Praproses deret waktu
# ---------------------------------------------------------------------------
def build_series(
    df: pd.DataFrame,
    time_col: str,
    value_col: str,
    hour_col: str | None = None,
    start: str = "2020-01-01 00:00",
    resample_hourly: bool = True,
    fill_method: str = "interpolate",
    last_days: int = 0,
    zero_as_missing: bool = False,
    max_gap_hours: int = 0,
) -> tuple[pd.Series, dict]:
    """
    Menghasilkan pd.Series float ber-index DatetimeIndex yang terurut.
    fill_method    : 'interpolate' | 'ffill' | 'drop'
    zero_as_missing: nilai tepat 0 dianggap data hilang (sensor mati/terputus).
    max_gap_hours  : celah hilang yang lebih panjang dari ini TIDAK diisi (tetap NaN) dan
                     nanti dilewati saat membuat jendela. 0 = isi semua celah.
    """
    info: dict = {"baris_awal": int(len(df))}
    values = to_numeric(df[value_col])

    if time_col == TIME_NONE:
        idx = pd.date_range(start=start, periods=len(df), freq="h")
        info["catatan_waktu"] = f"Tidak ada kolom waktu: index dibuat per jam mulai {start}."
    else:
        t = df[time_col]
        if hour_col:
            # gabungkan kolom tanggal + kolom jam (mis. 'Date' & 'Time')
            h = df[hour_col]
            if pd.api.types.is_numeric_dtype(h):  # jam berupa angka 0..23
                t = pd.to_datetime(t, errors="coerce").dt.normalize() + pd.to_timedelta(h, unit="h")
            else:
                t = pd.to_datetime(
                    pd.to_datetime(t, errors="coerce").dt.strftime("%Y-%m-%d") + " " + h.astype(str),
                    errors="coerce",
                )
        else:
            t = pd.to_datetime(t, errors="coerce", dayfirst=False)
        idx = pd.DatetimeIndex(t)

    s = pd.Series(values.to_numpy(dtype=float), index=idx, name=str(value_col))
    info["nilai_nol_jadi_hilang"] = 0
    if zero_as_missing:
        info["nilai_nol_jadi_hilang"] = int((s == 0).sum())
        s = s.mask(s == 0)
    n_bad_time = int(s.index.isna().sum())
    s = s[~s.index.isna()]
    info["waktu_tidak_valid_dibuang"] = n_bad_time

    s = s.sort_index()
    n_dup = int(s.index.duplicated().sum())
    if n_dup:
        s = s.groupby(level=0).mean()  # waktu ganda -> rata-rata
    info["waktu_ganda_dirata2"] = n_dup

    if resample_hourly:
        before = len(s)
        s = s.resample("h").mean()  # menyisipkan jam yang hilang sebagai NaN
        info["jam_disisipkan_resample"] = int(max(len(s) - before, 0))

    # buang NaN di awal/akhir deret (tidak bisa diinterpolasi dengan benar)
    if s.notna().any():
        s = s.loc[s.first_valid_index():s.last_valid_index()]
    info["nilai_hilang_sebelum_isi"] = int(s.isna().sum())

    long_gap = pd.Series(False, index=s.index)
    if max_gap_hours and max_gap_hours > 0 and fill_method != "drop":
        isna = s.isna()
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("sum")
        long_gap = isna & (run_len > int(max_gap_hours))
    info["celah_panjang_dibiarkan"] = int((long_gap & (long_gap != long_gap.shift())).sum())
    info["jam_dibiarkan_kosong"] = int(long_gap.sum())

    if fill_method == "interpolate":
        s = s.interpolate(method="time", limit_direction="both")
    elif fill_method == "ffill":
        s = s.ffill().bfill()
    else:
        s = s.dropna()
    if fill_method != "drop":
        s = s.mask(long_gap.reindex(s.index, fill_value=False))  # celah panjang tetap kosong

    if last_days and last_days > 0 and len(s):
        s = s[s.index >= s.index[-1] - pd.Timedelta(days=int(last_days))]

    info["baris_akhir"] = int(s.notna().sum())
    if len(s):
        info["mulai"] = str(s.index[0])
        info["selesai"] = str(s.index[-1])
    return s.astype(float), info


def infer_freq(index: pd.DatetimeIndex) -> pd.Timedelta:
    if len(index) < 2:
        return pd.Timedelta(hours=1)
    return pd.Series(index).diff().median()


# ---------------------------------------------------------------------------
# 3. Scaling, split, dan jendela
# ---------------------------------------------------------------------------
@dataclass
class MinMax:
    """MinMaxScaler sederhana ke rentang [0, 1]. Disimpan sebagai JSON (tanpa pickle)."""
    data_min: float = 0.0
    data_max: float = 1.0

    def fit(self, x: np.ndarray) -> "MinMax":
        self.data_min = float(np.nanmin(x))
        self.data_max = float(np.nanmax(x))
        if self.data_max == self.data_min:
            self.data_max = self.data_min + 1.0
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=float) - self.data_min) / (self.data_max - self.data_min)

    def inverse(self, x):
        return np.asarray(x, dtype=float) * (self.data_max - self.data_min) + self.data_min

    def to_dict(self) -> dict:
        return {"data_min": self.data_min, "data_max": self.data_max}

    @classmethod
    def from_dict(cls, d: dict) -> "MinMax":
        return cls(float(d["data_min"]), float(d["data_max"]))


def split_points(n: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return n_train, n_train + n_val


def make_windows(arr: np.ndarray, lookback: int, horizon: int, offset: int = 0
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    X[i] = arr[i : i+lookback]                     bentuk (N, lookback, 1)
    y[i] = arr[i+lookback : i+lookback+horizon]    bentuk (N, horizon)
    Jendela yang memuat NaN (celah panjang yang tidak diisi) dibuang.
    pos[i] = posisi (dalam deret penuh) target langkah pertama, = offset + i + lookback.
    """
    arr = np.asarray(arr, dtype=np.float32)
    n = len(arr) - lookback - horizon + 1
    if n <= 0:
        return (np.empty((0, lookback, 1), np.float32), np.empty((0, horizon), np.float32),
                np.empty((0,), int))
    win = np.lib.stride_tricks.sliding_window_view(arr, lookback + horizon)[:n]
    ok = ~np.isnan(win).any(axis=1)
    win = win[ok]
    pos = offset + np.nonzero(ok)[0] + lookback
    X = win[:, :lookback][..., None].copy()
    y = win[:, lookback:].copy()
    return X, y, pos


def prepare_datasets(
    series: pd.Series,
    lookback: int,
    horizon: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    scaler: MinMax | None = None,
) -> dict:
    """
    Split kronologis. Scaler di-fit HANYA pada bagian train (mencegah kebocoran data),
    kecuali scaler diberikan (mode muat model tersimpan).
    Jendela val/test boleh mengambil 'lookback' titik dari bagian sebelumnya sebagai input,
    tetapi target-nya selalu berada di bagian val/test.
    """
    values = series.to_numpy(dtype=float)
    n = len(values)
    i_tr, i_va = split_points(n, train_ratio, val_ratio)
    if scaler is None:
        scaler = MinMax().fit(values[:i_tr])
    scaled = scaler.transform(values).astype(np.float32)

    o_va, o_te = max(i_tr - lookback, 0), max(i_va - lookback, 0)
    X_tr, y_tr, _ = make_windows(scaled[:i_tr], lookback, horizon, 0)
    X_va, y_va, _ = make_windows(scaled[o_va:i_va], lookback, horizon, o_va)
    X_te, y_te, pos_te = make_windows(scaled[o_te:], lookback, horizon, o_te)

    return {
        "scaler": scaler,
        "scaled": scaled,
        "X_train": X_tr, "y_train": y_tr,
        "X_val": X_va, "y_val": y_va,
        "X_test": X_te, "y_test": y_te,
        "i_train_end": i_tr, "i_val_end": i_va,
        "test_target_pos": pos_te,  # posisi target t+1 tiap sampel test
        "index": series.index,
    }


# ---------------------------------------------------------------------------
# 4. Model
# ---------------------------------------------------------------------------
def build_model(kind: str, lookback: int, horizon: int, units: int = 64, n_layers: int = 1,
                dropout: float = 0.1, lr: float = 1e-3):
    """kind: 'LSTM' atau 'GRU'. Keluaran Dense(horizon) = prediksi multi-step langsung."""
    from tensorflow import keras

    Rnn = keras.layers.LSTM if kind.upper() == "LSTM" else keras.layers.GRU
    inp = keras.Input(shape=(lookback, 1), name="window")
    x = inp
    for i in range(n_layers):
        last = i == n_layers - 1
        x = Rnn(units, return_sequences=not last, name=f"{kind.lower()}_{i + 1}")(x)
        if dropout > 0:
            x = keras.layers.Dropout(dropout)(x)
    out = keras.layers.Dense(horizon, name="horizon")(x)
    model = keras.Model(inp, out, name=f"{kind.upper()}_L{lookback}_H{horizon}")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model


def train_model(model, data: dict, epochs: int = 20, batch_size: int = 64, patience: int = 5,
                extra_callbacks: list | None = None, verbose: int = 0) -> dict:
    from tensorflow import keras

    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True)]
    if extra_callbacks:
        cbs += extra_callbacks
    has_val = len(data["X_val"]) > 0
    hist = model.fit(
        data["X_train"], data["y_train"],
        validation_data=(data["X_val"], data["y_val"]) if has_val else None,
        epochs=epochs, batch_size=batch_size, shuffle=True,
        callbacks=cbs if has_val else (extra_callbacks or []), verbose=verbose,
    )
    return {k: [float(v) for v in vals] for k, vals in hist.history.items()}


def set_seed(seed: int = 42):
    from tensorflow import keras
    keras.utils.set_random_seed(int(seed))


# ---------------------------------------------------------------------------
# 5. Evaluasi
# ---------------------------------------------------------------------------
def metrics(y_true, y_pred, mape_eps: float = 1e-6) -> dict:
    """
    MAE, RMSE, MAPE (%), R2 pada skala asli.
    MAPE mengabaikan titik dengan |aktual| <= mape_eps (hindari pembagian dengan ~0).
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mask = np.abs(yt) > mape_eps
    mape = float(np.mean(np.abs(err[mask] / yt[mask])) * 100) if mask.any() else float("nan")
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "MAPE (%)": mape, "R2": float(r2)}


def evaluate(model, data: dict) -> dict:
    """Prediksi seluruh jendela test, balikkan ke skala asli, hitung metrik."""
    sc: MinMax = data["scaler"]
    if len(data["X_test"]) == 0:
        raise ValueError("Data test terlalu sedikit untuk lookback + horizon ini.")
    pred = model.predict(data["X_test"], verbose=0, batch_size=256)
    y_true = sc.inverse(data["y_test"])
    y_pred = sc.inverse(pred)
    horizon = y_true.shape[1]
    per_step = [metrics(y_true[:, k], y_pred[:, k]) for k in range(horizon)]
    return {
        "y_true": y_true, "y_pred": y_pred,
        "overall": metrics(y_true, y_pred),          # semua langkah horizon
        "step1": metrics(y_true[:, 0], y_pred[:, 0]),  # hanya t+1
        "per_step": per_step,
    }


def seasonal_naive(data: dict, season: int = 24) -> dict | None:
    """
    Baseline pembanding: prediksi jam t+h = nilai aktual `season` jam sebelumnya
    (untuk h > season dipakai kelipatan season). Model yang baik harus mengalahkan ini.
    """
    sc: MinMax = data["scaler"]
    pos = data["test_target_pos"]
    if len(pos) == 0:
        return None
    horizon = data["y_test"].shape[1]
    scaled = data["scaled"]
    k = np.arange(horizon)
    src = pos[:, None] + k[None, :] - season * np.ceil((k[None, :] + 1) / season).astype(int)
    if src.min() < 0:
        return None
    pred = scaled[src]
    ok = ~np.isnan(pred).any(axis=1)
    if not ok.any():
        return None
    return metrics(sc.inverse(data["y_test"][ok]), sc.inverse(pred[ok]))


def test_frame(data: dict, ev: dict, step: int = 1) -> pd.DataFrame:
    """DataFrame (waktu, aktual, prediksi) untuk langkah horizon ke-`step` pada data test."""
    k = step - 1
    idx = data["index"][data["test_target_pos"] + k]
    df = pd.DataFrame({"aktual": ev["y_true"][:, k], "prediksi": ev["y_pred"][:, k]}, index=idx)
    # sisipkan jam yang tidak punya sampel agar celah terlihat putus di grafik
    full = data["index"][(data["index"] >= idx.min()) & (data["index"] <= idx.max())]
    return df.reindex(full)


# ---------------------------------------------------------------------------
# 6. Prediksi ke depan
# ---------------------------------------------------------------------------
def forecast_future(model, series: pd.Series, scaler: MinMax, lookback: int, horizon: int,
                    n_future: int) -> pd.Series:
    """
    Ambil `lookback` titik terakhir, prediksi `horizon` langkah, sambungkan ke jendela,
    ulangi sampai `n_future` langkah tercapai (rekursif per blok).
    """
    last = series.to_numpy()[-lookback:]
    if np.isnan(last).any():
        raise ValueError(f"{lookback} jam terakhir data masih memuat celah kosong, jadi prediksi "
                         "ke depan tidak bisa dibuat. Perbesar batas celah yang diisi.")
    window = scaler.transform(last).astype(np.float32)
    out: list[float] = []
    while len(out) < n_future:
        pred = model.predict(window[None, :, None], verbose=0)[0]
        out.extend(pred.tolist())
        window = np.concatenate([window, pred.astype(np.float32)])[-lookback:]
    vals = scaler.inverse(np.array(out[:n_future]))
    step = infer_freq(series.index)
    idx = pd.date_range(series.index[-1] + step, periods=n_future, freq=step)
    return pd.Series(vals, index=idx, name="prediksi")


# ---------------------------------------------------------------------------
# 7. Simpan / muat
# ---------------------------------------------------------------------------
def model_to_bytes(model) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "model.keras")
        model.save(p)
        with open(p, "rb") as f:
            return f.read()


def model_from_bytes(b: bytes):
    from tensorflow import keras
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "model.keras")
        with open(p, "wb") as f:
            f.write(b)
        return keras.models.load_model(p)  # safe_mode=True (default)


def make_meta(scaler: MinMax, lookback: int, horizon: int, value_col: str, extra: dict | None = None) -> dict:
    meta = {"scaler": scaler.to_dict(), "lookback": int(lookback), "horizon": int(horizon),
            "value_col": str(value_col), "freq": "h"}
    if extra:
        meta.update(extra)
    return meta


def meta_to_bytes(meta: dict) -> bytes:
    return json.dumps(meta, indent=2, ensure_ascii=False, default=str).encode("utf-8")


# ---------------------------------------------------------------------------
# Data sintetis (untuk mencoba aplikasi tanpa data asli)
# ---------------------------------------------------------------------------
def synthetic_tide(start="2020-01-01", end="2022-12-31 23:00", seed=0, missing_frac=0.01) -> pd.DataFrame:
    """
    Deret pasang surut sintetis per jam: komponen M2, S2, K1, O1 + tren kecil + noise,
    dengan sebagian nilai dikosongkan untuk menguji pengisian nilai hilang.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h")
    t = np.arange(len(idx), dtype=float)  # jam
    comps = [(0.25, 12.42), (0.10, 12.00), (0.30, 23.93), (0.20, 25.82)]  # (amplitudo m, periode jam)
    y = 0.6 + 0.00001 * t
    for amp, per in comps:
        y += amp * np.cos(2 * np.pi * t / per + rng.uniform(0, 2 * np.pi))
    y += 0.05 * np.sin(2 * np.pi * t / (24 * 29.53))  # modulasi bulanan
    y += rng.normal(0, 0.03, len(t))
    y = y.round(3)
    y[rng.random(len(y)) < missing_frac] = np.nan
    return pd.DataFrame({"Date": idx, "Water Level": y})
