"""
train.py
Latih model LSTM dan/atau GRU di luar Streamlit, lalu simpan ke folder app/models/
agar app.py bisa memuatnya tanpa melatih ulang.

Contoh:
  python train.py                      # memakai file di folder data/
  python train.py --data data/Dataset_Pasut_2020-2022_rev.xlsx --epochs 60 --patience 8
  python train.py --data data/data.csv --models LSTM GRU --lookback 72 --horizon 24 --epochs 30

Hasil:
  model_lstm.keras, model_gru.keras, meta.json, metrics.json di app/models/ (atau --out)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))
import core  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Latih LSTM/GRU tinggi muka air (univariat, per jam)")
    p.add_argument("--data", help="Path file .xlsx/.xls/.csv (default: file di folder data/)")
    p.add_argument("--synthetic", action="store_true", help="Pakai data pasang surut sintetis")
    p.add_argument("--sheet", default=None)
    p.add_argument("--time-col", default=None, help="Kolom waktu (default: ditebak otomatis)")
    p.add_argument("--hour-col", default=None, help="Kolom jam terpisah (opsional)")
    p.add_argument("--value-col", default=None, help="Kolom tinggi muka air (default: ditebak)")
    p.add_argument("--fill", default="interpolate", choices=["interpolate", "ffill", "drop"])
    p.add_argument("--no-resample", action="store_true", help="Jangan resample ke per jam")
    p.add_argument("--keep-zeros", action="store_true",
                   help="Pertahankan nilai 0 (default: nilai tepat 0 dianggap data hilang)")
    p.add_argument("--max-gap", type=int, default=24,
                   help="Celah hilang > N jam tidak diisi dan dilewati (0 = isi semua)")
    p.add_argument("--models", nargs="+", default=["LSTM", "GRU"], choices=["LSTM", "GRU"])
    p.add_argument("--lookback", type=int, default=72)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--units", type=int, default=64)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=core.MODELS_DIR, help="Folder hasil (default: app/models)")
    a = p.parse_args()

    # 1) Data
    if a.data and a.synthetic:
        p.error("Pilih salah satu: --data atau --synthetic.")
    if not a.data and not a.synthetic:
        files = core.list_data_files()
        if len(files) != 1:
            p.error(f"Ada {len(files)} file data di {core.DATA_DIR}; tentukan dengan --data "
                    "atau pakai --synthetic.")
        a.data = os.path.join(core.DATA_DIR, files[0])
    if a.data:
        print("Data:", a.data)
        with open(a.data, "rb") as f:
            raw = f.read()
        df = core.read_table(raw, os.path.basename(a.data), a.sheet)
    else:
        print("Memakai data pasang surut sintetis 2020-2022.")
        df = core.synthetic_tide()
    g_time, g_val = core.guess_columns(df)
    time_col = a.time_col or g_time
    value_col = a.value_col or g_val
    series, info = core.build_series(df, time_col, value_col, hour_col=a.hour_col,
                                     resample_hourly=not a.no_resample, fill_method=a.fill,
                                     zero_as_missing=not a.keep_zeros, max_gap_hours=a.max_gap)
    print("Praproses:", json.dumps(info, ensure_ascii=False))

    # 2) Dataset
    data = core.prepare_datasets(series, a.lookback, a.horizon, a.train_ratio, a.val_ratio)
    print(f"Sampel train/val/test: {len(data['X_train'])}/{len(data['X_val'])}/{len(data['X_test'])}")

    # 3) Latih + evaluasi tiap model
    os.makedirs(a.out, exist_ok=True)
    all_metrics = {}
    for kind in a.models:
        core.set_seed(a.seed)
        model = core.build_model(kind, a.lookback, a.horizon, a.units, a.layers, a.dropout, a.lr)
        print(f"\n=== Melatih {kind} ===")
        core.train_model(model, data, a.epochs, a.batch, a.patience, verbose=2)
        ev = core.evaluate(model, data)
        all_metrics[kind] = {"semua_langkah": ev["overall"], "t+1": ev["step1"]}
        print(kind, "test (semua langkah):", ev["overall"])
        path = os.path.join(a.out, f"model_{kind.lower()}.keras")
        model.save(path)
        print("Disimpan:", path)

    base = core.seasonal_naive(data, 24)
    if base:
        all_metrics["Baseline_24jam_lalu"] = {"semua_langkah": base}
        print("Baseline (nilai 24 jam lalu):", base)

    # 4) Simpan meta (scaler + konfigurasi) dan metrik
    meta = core.make_meta(data["scaler"], a.lookback, a.horizon, value_col, extra={
        "time_col": time_col, "hour_col": a.hour_col, "train_ratio": a.train_ratio,
        "val_ratio": a.val_ratio, "models": a.models, "data_end": info.get("selesai"),
        "zero_as_missing": not a.keep_zeros, "max_gap_hours": a.max_gap,
    })
    with open(os.path.join(a.out, "meta.json"), "wb") as f:
        f.write(core.meta_to_bytes(meta))
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print("\nSelesai. File di folder:", os.path.abspath(a.out))


if __name__ == "__main__":
    main()