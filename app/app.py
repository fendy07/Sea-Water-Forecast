"""
app.py — Aplikasi Streamlit prediksi tinggi muka air (Ancol) per jam dengan LSTM dan GRU.
Jalankan dari root project:  streamlit run app/app.py
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
import core  # noqa: E402
import i18n  # noqa: E402

MODELS_DIR = core.MODELS_DIR
TEMPLATE_DIR = os.path.join(APP_DIR, "templates")
TEMPLATES = {
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "csv": "text/csv",
}
COLORS = {"LSTM": "#1f77b4", "GRU": "#d62728"}
NO_HOUR = "(tidak ada)"  # penanda internal; teks yang tampil diambil dari i18n

# Bahasa dibaca dari session_state karena dipakai sebelum menu bahasa digambar di sidebar.
LANG = st.session_state.get("lang", i18n.DEFAULT_LANG)


def t(key: str, **values) -> str:
    return i18n.translate(key, LANG, **values)


def keep_choices():
    """
    Dipanggil saat bahasa diganti. Teks opsi pada widget berawalan "opt_" ikut diterjemahkan,
    jadi pilihannya ditulis ulang di sini agar tidak kembali ke nilai awal.
    """
    for k in list(st.session_state):
        if str(k).startswith("opt_"):
            st.session_state[k] = st.session_state[k]


st.set_page_config(page_title=t("page_title"), page_icon = "🌊", layout="wide")


# ---------------------------------------------------------------------------
# Fungsi ber-cache (agar tidak dihitung ulang setiap interaksi)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_sheets(b: bytes, name: str):
    return core.list_sheets(b, name)


@st.cache_data(show_spinner=t("spin_read"))
def cached_read(b: bytes, name: str, sheet):
    return core.read_table(b, name, sheet)


@st.cache_data(show_spinner=False)
def cached_synthetic():
    return core.synthetic_tide()


@st.cache_data(show_spinner=t("spin_series"))
def cached_series(df, time_col, value_col, hour_col, start, resample, fill, last_days,
                  zero_as_missing, max_gap):
    return core.build_series(df, time_col, value_col, hour_col=hour_col, start=start,
                             resample_hourly=resample, fill_method=fill, last_days=last_days,
                             zero_as_missing=zero_as_missing, max_gap_hours=max_gap)


@st.cache_data(show_spinner=t("spin_windows"))
def cached_prepare(series, lookback, horizon, train_ratio, val_ratio, scaler_dict):
    scaler = core.MinMax.from_dict(scaler_dict) if scaler_dict else None
    return core.prepare_datasets(series, lookback, horizon, train_ratio, val_ratio, scaler)


@st.cache_resource(show_spinner=t("spin_model"))
def cached_load_model(b: bytes):
    return core.model_from_bytes(b)


@st.cache_data(show_spinner=t("spin_eval"))
def cached_eval(model_key: str, data_key: str, _model, _data):
    return core.evaluate(_model, _data)


def fingerprint(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, pd.Series):
            h.update(str(int(pd.util.hash_pandas_object(p, index=True).sum())).encode())
        elif isinstance(p, bytes):
            h.update(p)
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def make_progress_callback(bar, text, epochs, label):
    from tensorflow import keras

    class StProgress(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            bar.progress(min((epoch + 1) / epochs, 1.0))
            vl = logs.get("val_loss")
            vl_txt = f", val_loss {vl:.5f}" if vl is not None else ""
            text.caption(f"{label}: epoch {epoch + 1}/{epochs}, loss {logs.get('loss', 0):.5f}{vl_txt}")

    return StProgress()


# ---------------------------------------------------------------------------
# Sidebar 1: Data
# ---------------------------------------------------------------------------
st.title(t("title"))

sb = st.sidebar
sb.selectbox("Bahasa / Language", list(i18n.LANGUAGES), format_func=i18n.LANGUAGES.get,
             key="lang", on_change=keep_choices)

sb.header(t("h_data"))
local_files = core.list_data_files()
src = sb.radio(t("source"), (["folder"] if local_files else []) + ["upload", "synthetic"],
               format_func=lambda o: t(f"source_{o}"), horizontal=True, key="opt_source")

if src != "synthetic":
    if src == "folder":
        file_name = sb.selectbox(t("data_file"), local_files, key="data_file")
        with open(os.path.join(core.DATA_DIR, file_name), "rb") as f:
            file_bytes = f.read()
    else:
        up = sb.file_uploader(t("upload_data"), type=["xlsx", "xls", "csv"], key="upload_data",
                              help=t("upload_data_help"))
        for ext, mime in TEMPLATES.items():  # contoh isi file untuk dicoba atau diisi data sendiri
            with open(os.path.join(TEMPLATE_DIR, f"template_data.{ext}"), "rb") as f:
                sb.download_button(t("dl_template", format=ext.upper()), f.read(), file_name=f"template_data.{ext}",
                                   mime=mime, key=f"template_{ext}", on_click="ignore", width="stretch")
        if up is None:
            st.info(t("upload_hint"))
            st.stop()
        file_bytes, file_name = up.getvalue(), up.name
    sheets = cached_sheets(file_bytes, file_name)
    sheet = sb.selectbox(t("sheet"), sheets, key=f"sheet_{fingerprint(sheets)}") if len(sheets) > 1 else None
    try:
        df_raw = cached_read(file_bytes, file_name, sheet)
    except Exception as e:  # file rusak / format tidak dikenal
        st.error(t("read_failed", error=e))
        st.stop()
else:
    df_raw = cached_synthetic()

if df_raw.empty:
    st.error(t("no_rows"))
    st.stop()

cols = list(df_raw.columns)
g_time, g_val = core.guess_columns(df_raw)
cols_id = fingerprint(cols)  # file dengan kolom berbeda -> pilihan kolom ditebak ulang
time_opts = [core.TIME_NONE] + cols
time_col = sb.selectbox(t("time_col"), time_opts, index=time_opts.index(g_time), key=f"opt_time_col_{cols_id}",
                        format_func=lambda c: t("time_none") if c == core.TIME_NONE else str(c))
hour_choice = sb.selectbox(t("hour_col"), [NO_HOUR] + cols, help=t("hour_help"), key=f"opt_hour_col_{cols_id}",
                           format_func=lambda c: t("hour_none") if c == NO_HOUR else str(c))
hour_col = None if hour_choice == NO_HOUR else hour_choice
start = "2020-01-01 00:00"
if time_col == core.TIME_NONE:
    start = sb.text_input(t("start_time"), start, key="start_time")
value_col = sb.selectbox(t("value_col"), cols, index=cols.index(g_val), key=f"value_col_{cols_id}")

sb.header(t("h_prep"))
resample = sb.checkbox(t("resample"), value=True, key="resample")
fill = sb.selectbox(t("fill"), ["interpolate", "ffill", "drop"], format_func=lambda o: t(f"fill_{o}"),
                    key="opt_fill")
zero_as_missing = sb.checkbox(t("zero_missing"), value=True, help=t("zero_missing_help"), key="zero_missing")
max_gap = int(sb.number_input(t("max_gap"), min_value=0, value=24, step=6, help=t("max_gap_help"),
                              key="max_gap"))
last_days = sb.number_input(t("last_days"), min_value=0, value=0, step=30, help=t("last_days_help"),
                            key="last_days")

try:
    series, info = cached_series(df_raw, time_col, value_col, hour_col, start, resample, fill, int(last_days),
                                 zero_as_missing, max_gap)
except Exception as e:
    st.error(t("prep_failed", error=e))
    st.stop()

if info["baris_akhir"] < 300:
    st.error(t("too_few_points", n=info["baris_akhir"]))
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar 3: Model
# ---------------------------------------------------------------------------
sb.header(t("h_model"))
has_local_models = os.path.isdir(MODELS_DIR) and any(f.endswith(".keras") for f in os.listdir(MODELS_DIR))
mode = sb.radio(t("mode"), ["train", "load"], index=1 if has_local_models else 0,
                format_func=lambda o: t(f"mode_{o}"), key="opt_mode")

n_future = int(sb.number_input(t("n_future"), 1, 24 * 30, 72, step=24, key="n_future"))
train_ratio = sb.slider(t("train_ratio"), 0.50, 0.90, 0.70, 0.05, key="train_ratio")
val_ratio = sb.slider(t("val_ratio"), 0.05, 0.30, 0.15, 0.05, key="val_ratio")
if train_ratio + val_ratio >= 0.95:
    sb.error(t("ratio_error"))
    st.stop()

results: dict = {}       # kind/label -> {"model", "ev", "history", "train_time"}
data = None
lookback = horizon = None
run_key = None

if mode == "train":
    kinds = sb.multiselect(t("models"), ["LSTM", "GRU"], default=["LSTM", "GRU"], key="kinds")
    lookback = int(sb.slider(t("lookback"), 12, 336, 72, 12, key="lookback"))
    horizon = int(sb.slider(t("horizon"), 1, 168, 24, 1, key="horizon"))
    with sb.expander(t("hyperparams")):
        units = st.select_slider(t("units"), [16, 32, 64, 128], value=64, key="units")
        n_layers = st.radio(t("n_layers"), [1, 2], horizontal=True, key="n_layers")
        dropout = st.slider(t("dropout"), 0.0, 0.5, 0.1, 0.05, key="dropout")
        epochs = st.number_input(t("epochs"), 1, 300, 15, key="epochs")
        batch = st.select_slider(t("batch"), [32, 64, 128, 256], value=128, key="batch")
        lr = st.select_slider(t("lr"), [1e-2, 3e-3, 1e-3, 3e-4, 1e-4], value=1e-3, key="lr")
        patience = st.number_input(t("patience"), 1, 50, 4, key="patience")
        seed = st.number_input(t("seed"), 0, 99999, 42, key="seed")
    if not kinds:
        st.warning(t("pick_model"))
        st.stop()

    data = cached_prepare(series, lookback, horizon, train_ratio, val_ratio, None)
    if min(len(data["X_train"]), len(data["X_val"]), len(data["X_test"])) == 0:
        st.error(t("too_short_train"))
        st.stop()

    hp = dict(lookback=lookback, horizon=horizon, units=units, n_layers=n_layers, dropout=dropout,
              epochs=int(epochs), batch=int(batch), lr=lr, patience=int(patience), seed=int(seed),
              train_ratio=train_ratio, val_ratio=val_ratio)
    run_key = fingerprint(series, hp)
    runs = st.session_state.setdefault("runs", {})

    if sb.button(t("train_button"), type="primary", key="train_button"):
        runs.pop(run_key, None)
        trained = {}
        for kind in kinds:
            st.subheader(t("training", model=kind))
            bar, txt = st.progress(0.0), st.empty()
            core.set_seed(hp["seed"])
            model = core.build_model(kind, lookback, horizon, units, n_layers, dropout, lr)
            t0 = time.time()
            hist = core.train_model(model, data, hp["epochs"], hp["batch"], hp["patience"],
                                    extra_callbacks=[make_progress_callback(bar, txt, hp["epochs"], kind)])
            bar.progress(1.0)
            trained[kind] = {"model": model, "history": hist, "ev": core.evaluate(model, data),
                             "train_time": time.time() - t0, "epochs_run": len(hist["loss"])}
        runs[run_key] = trained
        # Simpan maksimal 3 konfigurasi terakhir agar memori tidak penuh
        for k in list(runs)[:-3]:
            runs.pop(k)
        st.rerun()

    stored = runs.get(run_key, {})
    results = {k: v for k, v in stored.items() if k in kinds}
    if not results:
        st.info(t("train_hint"))

else:  # ------------------------------ Muat model tersimpan
    msrc = sb.radio(t("model_source"), (["folder"] if has_local_models else []) + ["upload"],
                    format_func=lambda o: t(f"model_{o}"), key="opt_model_source")
    meta, model_files = None, {}
    if msrc == "folder":
        mp = os.path.join(MODELS_DIR, "meta.json")
        if os.path.exists(mp):
            with open(mp, "rb") as f:
                meta = json.loads(f.read())
        for fn in sorted(os.listdir(MODELS_DIR)):
            if fn.endswith(".keras"):
                with open(os.path.join(MODELS_DIR, fn), "rb") as f:
                    model_files[fn] = f.read()
    else:
        mf = sb.file_uploader(t("upload_meta"), type=["json"], key="upload_meta")
        kf = sb.file_uploader(t("upload_keras"), type=["keras"], accept_multiple_files=True, key="upload_keras")
        if mf is not None:
            meta = json.loads(mf.getvalue())
        for f in kf or []:
            model_files[f.name] = f.getvalue()

    if meta is None or not model_files:
        st.info(t("need_model_files"))
        st.stop()

    lookback, horizon = int(meta["lookback"]), int(meta["horizon"])
    sb.caption(t("from_meta", lookback=lookback, horizon=horizon))
    if meta.get("value_col") and meta["value_col"] != str(value_col):
        st.warning(t("col_mismatch", trained=meta["value_col"], selected=value_col))
    data = cached_prepare(series, lookback, horizon, train_ratio, val_ratio, meta["scaler"])
    if len(data["X_test"]) == 0:
        st.error(t("too_short_load"))
        st.stop()
    data_key = fingerprint(series, lookback, horizon, train_ratio, val_ratio, meta["scaler"])
    for fn, b in model_files.items():
        label = "GRU" if "gru" in fn.lower() else ("LSTM" if "lstm" in fn.lower() else fn)
        if label in results:
            label = fn
        try:
            model = cached_load_model(b)
        except Exception as e:
            st.error(t("load_failed", file=fn, error=e))
            continue
        if tuple(model.input_shape[1:]) != (lookback, 1) or model.output_shape[-1] != horizon:
            st.error(t("shape_mismatch", file=fn, shape_in=model.input_shape, shape_out=model.output_shape,
                       lookback=lookback, horizon=horizon))
            continue
        results[label] = {"model": model, "history": None,
                          "ev": cached_eval(fingerprint(b), data_key, model, data)}
    st.caption(t("split_note"))

# ---------------------------------------------------------------------------
# Tampilan utama
# ---------------------------------------------------------------------------
tab_data, tab_eval, tab_future = st.tabs([t("tab_data"), t("tab_eval"), t("tab_future")])

with tab_data:
    c = st.columns(6)
    c[0].metric(t("m_points"), f"{info['baris_akhir']:,}")
    c[1].metric(t("m_dup"), f"{info['waktu_ganda_dirata2']:,}")
    c[2].metric(t("m_inserted"), f"{info.get('jam_disisipkan_resample', 0):,}")
    c[3].metric(t("m_zero"), f"{info.get('nilai_nol_jadi_hilang', 0):,}")
    c[4].metric(t("m_filled"), f"{info['nilai_hilang_sebelum_isi'] - info.get('jam_dibiarkan_kosong', 0):,}")
    c[5].metric(t("m_empty"), f"{info.get('jam_dibiarkan_kosong', 0):,}",
                help=t("m_empty_help", n=info.get("celah_panjang_dibiarkan", 0)))
    st.caption(t("period", start=info.get("mulai"), end=info.get("selesai"))
               + (t("no_time_note", start=start) if time_col == core.TIME_NONE else ""))
    idx = series.index
    i_tr, i_va = core.split_points(len(series), train_ratio, val_ratio)
    fig = go.Figure(go.Scattergl(x=idx, y=series.values, mode="lines", name=str(value_col), connectgaps=False,
                                 line=dict(width=1, color="#555")))
    for a, b, name, col in [(0, i_tr, t("split_train"), "rgba(31,119,180,0.07)"),
                            (i_tr, i_va, t("split_val"), "rgba(255,165,0,0.12)"),
                            (i_va, len(idx), t("split_test"), "rgba(44,160,44,0.12)")]:
        if b > a:
            fig.add_vrect(x0=idx[a], x1=idx[b - 1], fillcolor=col, line_width=0,
                          annotation_text=name, annotation_position="top left")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title=str(value_col),
                      xaxis=dict(rangeslider=dict(visible=True)))
    st.plotly_chart(fig, width="stretch")
    with st.expander(t("raw_data")):
        st.dataframe(df_raw.head(200), width="stretch")
        st.dataframe(series.describe().to_frame().T, width="stretch")

with tab_eval:
    if not results:
        st.info(t("no_model"))
    else:
        # Tabel metrik
        col_model, col_scope = t("col_model"), t("col_scope")
        scope_all = t("scope_all", horizon=horizon)
        rows = []
        for k, r in results.items():
            rows.append({col_model: k, col_scope: scope_all, **r["ev"]["overall"]})
            rows.append({col_model: k, col_scope: t("scope_first"), **r["ev"]["step1"]})
        base_m = core.seasonal_naive(data, 24)
        if base_m:
            rows.append({col_model: t("baseline"), col_scope: scope_all, **base_m})
        mdf = pd.DataFrame(rows)
        extra = {k: r for k, r in results.items() if r.get("train_time")}
        st.subheader(t("metrics_title"))
        st.dataframe(mdf.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "MAPE (%)": "{:.2f}", "R2": "{:.4f}"}),
                     width="stretch", hide_index=True)
        if extra:
            st.caption(" | ".join(t("train_time", model=k, epochs=r["epochs_run"], seconds=r["train_time"])
                                  for k, r in extra.items()))
        st.caption(t("metrics_note"))

        # Grafik aktual vs prediksi
        step = st.slider(t("step"), 1, horizon, 1, help=t("step_help", horizon=horizon),
                         key="step") if horizon > 1 else 1
        fig = go.Figure()
        base = core.test_frame(data, next(iter(results.values()))["ev"], step)
        fig.add_trace(go.Scattergl(x=base.index, y=base["aktual"], name=t("actual"), mode="lines",
                                   line=dict(color="#333", width=1.5)))
        export = base[["aktual"]].rename(columns={"aktual": t("csv_actual")})
        for k, r in results.items():
            tf_ = core.test_frame(data, r["ev"], step)
            export[t("csv_prediction", model=k)] = tf_["prediksi"]
            fig.add_trace(go.Scattergl(x=tf_.index, y=tf_["prediksi"], name=t("prediction_of", model=k),
                                       mode="lines", line=dict(width=1.2, color=COLORS.get(k))))
        fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10),
                          title=t("actual_vs_pred", step=step),
                          yaxis_title=str(value_col), xaxis=dict(rangeslider=dict(visible=True)))
        st.plotly_chart(fig, width="stretch")
        st.download_button(t("dl_test"), export.to_csv().encode("utf-8"),
                           file_name=t("dl_test_file", step=step), mime="text/csv")

        c1, c2 = st.columns(2)
        if horizon > 1:
            f2 = go.Figure()
            for k, r in results.items():
                f2.add_trace(go.Scatter(x=list(range(1, horizon + 1)),
                                        y=[m["RMSE"] for m in r["ev"]["per_step"]],
                                        name=k, mode="lines+markers", line=dict(color=COLORS.get(k))))
            f2.update_layout(height=320, title=t("rmse_per_step"), xaxis_title=t("hours_ahead"),
                             yaxis_title="RMSE", margin=dict(l=10, r=10, t=40, b=10))
            c1.plotly_chart(f2, width="stretch")
        hist_models = {k: r for k, r in results.items() if r.get("history")}
        if hist_models:
            f3 = go.Figure()
            for k, r in hist_models.items():
                h = r["history"]
                f3.add_trace(go.Scatter(y=h["loss"], name=f"{k} loss", line=dict(color=COLORS.get(k))))
                if "val_loss" in h:
                    f3.add_trace(go.Scatter(y=h["val_loss"], name=f"{k} val_loss",
                                            line=dict(color=COLORS.get(k), dash="dash")))
            f3.update_layout(height=320, title=t("loss_curve"), xaxis_title="epoch",
                             margin=dict(l=10, r=10, t=40, b=10))
            c2.plotly_chart(f3, width="stretch")

with tab_future:
    if not results:
        st.info(t("no_model"))
    else:
        if series.iloc[-lookback:].isna().any():
            st.error(t("last_window_gap", lookback=lookback))
            st.stop()
        scaler = data["scaler"]
        fc_cache = st.session_state.setdefault("forecast_cache", {})
        fcs = {}
        for k, r in results.items():
            ck = (run_key or "muat", k, id(r["model"]), n_future, fingerprint(series))
            if ck not in fc_cache:
                try:
                    fc_cache[ck] = core.forecast_future(r["model"], series, scaler, lookback, horizon, n_future)
                except ValueError as e:
                    st.error(str(e))
                    st.stop()
            fcs[k] = fc_cache[ck]
        hist_hours = st.slider(t("history_hours"), 24, 24 * 30, min(24 * 7, len(series)), 24, key="history_hours")
        hist = series.iloc[-hist_hours:]
        fig = go.Figure(go.Scatter(x=hist.index, y=hist.values, name=t("recent_data"),
                                   line=dict(color="#333", width=1.5)))
        for k, fc in fcs.items():
            fig.add_trace(go.Scatter(x=fc.index, y=fc.values, name=t("prediction_of", model=k),
                                     line=dict(color=COLORS.get(k), width=2, dash="dot")))
        fig.add_vline(x=series.index[-1], line_dash="dash", line_color="gray")
        fig.update_layout(height=450, margin=dict(l=10, r=10, t=30, b=10),
                          title=t("forecast_title", n=n_future, last=series.index[-1]),
                          yaxis_title=str(value_col))
        st.plotly_chart(fig, width="stretch")
        if n_future > horizon:
            st.caption(t("recursive_note", horizon=horizon, n=n_future))
        fdf = pd.DataFrame({t("csv_prediction", model=k): fc for k, fc in fcs.items()})
        fdf.index.name = t("csv_time")
        st.dataframe(fdf, width="stretch", height=260)
        st.download_button(t("dl_future"), fdf.to_csv().encode("utf-8"),
                           file_name=t("dl_future_file"), mime="text/csv")

        if mode == "train":
            st.subheader(t("save_title"))
            st.caption(t("save_note"))
            meta = core.make_meta(scaler, lookback, horizon, value_col, extra={
                "train_ratio": train_ratio, "val_ratio": val_ratio, "models": list(results)})
            cols_dl = st.columns(len(results) + 1)
            cols_dl[0].download_button("meta.json", core.meta_to_bytes(meta), file_name="meta.json",
                                       mime="application/json")
            for i, (k, r) in enumerate(results.items(), start=1):
                bkey = ("bytes", run_key, k)
                if bkey not in fc_cache:
                    fc_cache[bkey] = core.model_to_bytes(r["model"])
                cols_dl[i].download_button(f"model_{k.lower()}.keras", fc_cache[bkey],
                                           file_name=f"model_{k.lower()}.keras",
                                           mime="application/octet-stream")
