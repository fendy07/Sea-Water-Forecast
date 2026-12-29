"""
i18n.py
Teks antarmuka app.py dalam Bahasa Indonesia ("id") dan Inggris ("en").

Menambah teks  : tambahkan kunci baru di TEXT, isi untuk semua bahasa di LANGUAGES.
Menambah bahasa: tambahkan kodenya di LANGUAGES, lalu isi terjemahannya di tiap kunci TEXT.
"""

LANGUAGES = {"id": "Bahasa Indonesia", "en": "English"}
DEFAULT_LANG = "id"

TEXT = {
    # Umum
    "page_title": {
        "id": "Prediksi Tinggi Muka Air Ancol",
        "en": "Ancol Water Level Forecast"},
    "title": {
        "id": "Prediksi Pasang Surut Air Laut Pantai Ancol Jakarta (per jam) dengan LSTM & GRU",
        "en": "Hourly Sea Tide Forecast for Ancol Beach, Jakarta, with LSTM & GRU"},

    # Spinner
    "spin_read": {"id": "Membaca file...", "en": "Reading file..."},
    "spin_series": {"id": "Praproses data...", "en": "Preprocessing data..."},
    "spin_windows": {"id": "Menyiapkan jendela data...", "en": "Preparing data windows..."},
    "spin_model": {"id": "Memuat model...", "en": "Loading model..."},
    "spin_eval": {"id": "Mengevaluasi model...", "en": "Evaluating model..."},

    # Sidebar 1: data
    "h_data": {"id": "1. Data", "en": "1. Data"},
    "source": {"id": "Sumber data", "en": "Data source"},
    "source_folder": {"id": "Folder data/", "en": "data/ folder"},
    "source_upload": {"id": "Unggah file", "en": "Upload file"},
    "source_synthetic": {"id": "Data contoh sintetis", "en": "Synthetic sample data"},
    "data_file": {"id": "File data", "en": "Data file"},
    "upload_data": {"id": "File .xlsx / .xls / .csv", "en": ".xlsx / .xls / .csv file"},
    "upload_hint": {
        "id": "Unggah file data di sidebar. Belum punya? Unduh **template data** di bawah kotak "
              "unggah lalu unggah kembali, atau pilih **Data contoh sintetis**.",
        "en": "Upload a data file in the sidebar. Don't have one? Download the **data template** below the "
              "upload box and upload it, or choose **Synthetic sample data**."},
    "upload_data_help": {
        "id": "Butuh kolom waktu dan kolom tinggi muka air (per jam), minimal 300 baris. "
              "Template berisi contoh data Mei 2022.",
        "en": "Needs a time column and a water level column (hourly), at least 300 rows. "
              "The template contains sample data from May 2022."},
    "dl_template": {"id": "Unduh template {format}", "en": "Download {format} template"},
    "sheet": {"id": "Sheet", "en": "Sheet"},
    "read_failed": {"id": "Gagal membaca file: {error}", "en": "Could not read the file: {error}"},
    "no_rows": {"id": "File tidak berisi baris data.", "en": "The file contains no data rows."},
    "time_col": {"id": "Kolom tanggal/waktu", "en": "Date/time column"},
    "time_none": {"id": "(tidak ada kolom waktu)", "en": "(no time column)"},
    "hour_col": {"id": "Kolom jam terpisah (opsional)", "en": "Separate hour column (optional)"},
    "hour_none": {"id": "(tidak ada)", "en": "(none)"},
    "hour_help": {
        "id": "Isi jika tanggal dan jam ada di kolom berbeda.",
        "en": "Set this if the date and the hour are in different columns."},
    "start_time": {"id": "Waktu awal (index dibuat per jam)", "en": "Start time (an hourly index is created)"},
    "value_col": {"id": "Kolom tinggi muka air", "en": "Water level column"},

    # Sidebar 2: praproses
    "h_prep": {"id": "2. Praproses", "en": "2. Preprocessing"},
    "resample": {
        "id": "Resample ke per jam (sisipkan jam yang hilang)",
        "en": "Resample to hourly (insert missing hours)"},
    "fill": {"id": "Isi nilai hilang", "en": "Fill missing values"},
    "fill_interpolate": {"id": "Interpolasi waktu", "en": "Time interpolation"},
    "fill_ffill": {"id": "Forward fill", "en": "Forward fill"},
    "fill_drop": {"id": "Buang baris", "en": "Drop rows"},
    "zero_missing": {
        "id": "Anggap nilai tepat 0 sebagai data hilang",
        "en": "Treat values of exactly 0 as missing"},
    "zero_missing_help": {
        "id": "Pada data pasut Ancol, nilai 0.000 muncul berjam-jam sampai sebulan "
              "(sensor mati), bukan tinggi muka air sebenarnya.",
        "en": "In the Ancol tide data, 0.000 appears for hours up to a whole month "
              "(sensor offline); it is not a real water level."},
    "max_gap": {
        "id": "Isi celah hilang maks. (jam, 0 = isi semua)",
        "en": "Longest gap to fill (hours, 0 = fill all)"},
    "max_gap_help": {
        "id": "Celah yang lebih panjang tidak diisi garis interpolasi; jendela yang "
              "melewatinya tidak dipakai untuk latih/uji.",
        "en": "Longer gaps are not filled in; windows that cross them are not used "
              "for training or testing."},
    "last_days": {
        "id": "Pakai N hari terakhir saja (0 = semua)",
        "en": "Use only the last N days (0 = all)"},
    "last_days_help": {
        "id": "Mengurangi data mempercepat pelatihan di Streamlit Cloud.",
        "en": "Using less data speeds up training on Streamlit Cloud."},
    "prep_failed": {"id": "Praproses gagal: {error}", "en": "Preprocessing failed: {error}"},
    "too_few_points": {
        "id": "Data setelah praproses hanya {n} titik. Periksa pilihan kolom "
              "(kolom waktu dan kolom tinggi muka air) atau gunakan data yang lebih panjang.",
        "en": "Only {n} data points are left after preprocessing. Check the selected columns "
              "(time and water level) or use a longer dataset."},

    # Sidebar 3: model
    "h_model": {"id": "3. Model", "en": "3. Model"},
    "mode": {"id": "Mode", "en": "Mode"},
    "mode_train": {"id": "Latih di aplikasi", "en": "Train in the app"},
    "mode_load": {"id": "Muat model tersimpan (.keras)", "en": "Load saved model (.keras)"},
    "n_future": {"id": "Prediksi ke depan (jam)", "en": "Forecast length (hours)"},
    "train_ratio": {"id": "Proporsi train", "en": "Training share"},
    "val_ratio": {"id": "Proporsi validasi", "en": "Validation share"},
    "ratio_error": {
        "id": "Train + validasi harus < 0.95 agar ada data test.",
        "en": "Training + validation must be < 0.95 to leave some test data."},
    "models": {"id": "Model", "en": "Models"},
    "lookback": {"id": "Lookback / window (jam)", "en": "Lookback / window (hours)"},
    "horizon": {"id": "Horizon output model (jam)", "en": "Model output horizon (hours)"},
    "hyperparams": {"id": "Hiperparameter", "en": "Hyperparameters"},
    "units": {"id": "Unit per layer", "en": "Units per layer"},
    "n_layers": {"id": "Jumlah layer", "en": "Number of layers"},
    "dropout": {"id": "Dropout", "en": "Dropout"},
    "epochs": {"id": "Epoch maks.", "en": "Max epochs"},
    "batch": {"id": "Batch size", "en": "Batch size"},
    "lr": {"id": "Learning rate", "en": "Learning rate"},
    "patience": {"id": "Early stopping patience", "en": "Early stopping patience"},
    "seed": {"id": "Seed", "en": "Seed"},
    "pick_model": {
        "id": "Pilih minimal satu model (LSTM atau GRU).",
        "en": "Choose at least one model (LSTM or GRU)."},
    "too_short_train": {
        "id": "Data terlalu pendek untuk lookback + horizon ini. Kecilkan lookback/horizon.",
        "en": "The data is too short for this lookback + horizon. Reduce the lookback or horizon."},
    "train_button": {"id": "Latih model", "en": "Train model"},
    "training": {"id": "Melatih {model}", "en": "Training {model}"},
    "train_hint": {
        "id": "Atur parameter di sidebar lalu klik **Latih model**. Hasil pelatihan disimpan "
              "selama sesi, jadi mengubah tampilan tidak melatih ulang. Mengubah data atau "
              "parameter model memerlukan pelatihan baru.",
        "en": "Set the parameters in the sidebar, then click **Train model**. Training results are kept "
              "for the session, so changing the display does not retrain. Changing the data or "
              "model parameters requires new training."},
    "model_source": {"id": "Sumber model", "en": "Model source"},
    "model_folder": {"id": "Folder app/models/", "en": "app/models/ folder"},
    "model_upload": {"id": "Unggah file", "en": "Upload files"},
    "upload_meta": {
        "id": "meta.json (hasil train.py / unduhan aplikasi)",
        "en": "meta.json (from train.py or downloaded from the app)"},
    "upload_keras": {
        "id": "File model .keras (boleh lebih dari satu)",
        "en": ".keras model files (one or more)"},
    "need_model_files": {
        "id": "Butuh **meta.json** dan minimal satu file **.keras**. Keduanya dihasilkan oleh "
              "`train.py`, atau bisa diunduh dari mode *Latih di aplikasi*.",
        "en": "**meta.json** and at least one **.keras** file are required. Both are produced by "
              "`train.py`, or can be downloaded from the *Train in the app* mode."},
    "from_meta": {
        "id": "Dari meta.json: lookback {lookback} jam, horizon {horizon} jam.",
        "en": "From meta.json: lookback {lookback} hours, horizon {horizon} hours."},
    "col_mismatch": {
        "id": "Model dilatih pada kolom '{trained}', sedangkan kolom yang dipilih "
              "'{selected}'. Pastikan satuannya sama.",
        "en": "The model was trained on column '{trained}', but the selected column is "
              "'{selected}'. Make sure the units match."},
    "too_short_load": {
        "id": "Data terlalu pendek untuk lookback + horizon model ini.",
        "en": "The data is too short for this model's lookback + horizon."},
    "load_failed": {"id": "Gagal memuat {file}: {error}", "en": "Could not load {file}: {error}"},
    "shape_mismatch": {
        "id": "{file}: bentuk input/output {shape_in}->{shape_out} "
              "tidak cocok dengan meta.json (lookback {lookback}, horizon {horizon}).",
        "en": "{file}: input/output shape {shape_in}->{shape_out} "
              "does not match meta.json (lookback {lookback}, horizon {horizon})."},
    "split_note": {
        "id": "Catatan: jika data test di sini ikut dipakai saat model dilatih, metrik akan "
              "terlihat lebih baik dari kenyataan. Gunakan proporsi split yang sama dengan saat pelatihan.",
        "en": "Note: if the test data here was also used to train the model, the metrics will "
              "look better than they really are. Use the same split as in training."},

    # Tab
    "tab_data": {"id": "Data", "en": "Data"},
    "tab_eval": {"id": "Evaluasi pada data test", "en": "Evaluation on test data"},
    "tab_future": {"id": "Prediksi ke depan", "en": "Forecast"},
    "no_model": {
        "id": "Belum ada model. Latih atau muat model dulu.",
        "en": "No model yet. Train or load a model first."},

    # Tab data
    "m_points": {"id": "Titik berisi nilai", "en": "Points with values"},
    "m_dup": {"id": "Waktu ganda", "en": "Duplicate times"},
    "m_inserted": {"id": "Jam disisipkan", "en": "Hours inserted"},
    "m_zero": {"id": "Nilai 0 jadi hilang", "en": "Zeros set to missing"},
    "m_filled": {"id": "Jam hilang diisi", "en": "Missing hours filled"},
    "m_empty": {"id": "Jam dibiarkan kosong", "en": "Hours left empty"},
    "m_empty_help": {
        "id": "{n} celah lebih panjang dari batas pengisian",
        "en": "Gaps longer than the fill limit: {n}"},
    "period": {"id": "Periode: {start} s.d. {end}. ", "en": "Period: {start} to {end}. "},
    "no_time_note": {
        "id": "Tidak ada kolom waktu: index dibuat per jam mulai {start}.",
        "en": "No time column: an hourly index was created starting at {start}."},
    "split_train": {"id": "train", "en": "train"},
    "split_val": {"id": "validasi", "en": "validation"},
    "split_test": {"id": "test", "en": "test"},
    "raw_data": {"id": "Lihat data mentah dan statistik", "en": "View raw data and statistics"},

    # Tab evaluasi
    "col_model": {"id": "Model", "en": "Model"},
    "col_scope": {"id": "Cakupan", "en": "Scope"},
    "scope_all": {"id": "semua {horizon} langkah", "en": "all {horizon} steps"},
    "scope_first": {"id": "t+1 saja", "en": "t+1 only"},
    "baseline": {"id": "Baseline (nilai 24 jam lalu)", "en": "Baseline (value 24 hours earlier)"},
    "metrics_title": {
        "id": "Metrik pada data test (skala asli)",
        "en": "Metrics on test data (original scale)"},
    "train_time": {
        "id": "{model}: {epochs} epoch, {seconds:.0f} detik",
        "en": "{model}: {epochs} epochs, {seconds:.0f} seconds"},
    "metrics_note": {
        "id": "MAPE mengabaikan titik dengan nilai aktual 0. Jika tinggi muka air diukur "
              "terhadap datum sehingga ada nilai mendekati 0 atau negatif, MAPE bisa sangat besar; "
              "andalkan MAE/RMSE. Baseline = tebakan 'sama dengan 24 jam sebelumnya'; model "
              "yang berguna seharusnya punya RMSE lebih kecil dari baseline.",
        "en": "MAPE ignores points whose actual value is 0. If the water level is measured "
              "against a datum, so that some values are near 0 or negative, MAPE can be very large; "
              "rely on MAE/RMSE. Baseline = guessing 'same as 24 hours earlier'; a useful model "
              "should have a lower RMSE than the baseline."},
    "step": {"id": "Tampilkan prediksi langkah ke-", "en": "Show predictions for step"},
    "step_help": {
        "id": "1 = prediksi 1 jam ke depan dari setiap jendela; "
              "{horizon} = prediksi {horizon} jam ke depan.",
        "en": "1 = prediction 1 hour ahead of each window; "
              "{horizon} = prediction {horizon} hours ahead."},
    "actual": {"id": "Aktual", "en": "Actual"},
    "prediction_of": {"id": "Prediksi {model}", "en": "{model} prediction"},
    "actual_vs_pred": {
        "id": "Aktual vs prediksi (t+{step}) pada data test",
        "en": "Actual vs predicted (t+{step}) on test data"},
    "dl_test": {"id": "Unduh prediksi test (CSV)", "en": "Download test predictions (CSV)"},
    "dl_test_file": {"id": "prediksi_test_t{step}.csv", "en": "test_predictions_t{step}.csv"},
    "rmse_per_step": {"id": "RMSE per langkah horizon", "en": "RMSE per horizon step"},
    "hours_ahead": {"id": "jam ke depan", "en": "hours ahead"},
    "loss_curve": {"id": "Kurva loss (MSE, skala 0-1)", "en": "Loss curve (MSE, 0-1 scale)"},

    # Tab prediksi ke depan
    "last_window_gap": {
        "id": "{lookback} jam terakhir data masih memuat celah kosong, jadi prediksi "
              "ke depan tidak bisa dibuat. Perbesar batas celah yang diisi.",
        "en": "The last {lookback} hours of data still contain empty gaps, so no forecast "
              "can be made. Increase the longest gap to fill."},
    "history_hours": {"id": "Riwayat yang ditampilkan (jam)", "en": "History shown (hours)"},
    "recent_data": {"id": "Data terakhir", "en": "Recent data"},
    "forecast_title": {
        "id": "Prediksi {n} jam setelah {last}",
        "en": "{n}-hour forecast after {last}"},
    "recursive_note": {
        "id": "Model memprediksi {horizon} jam sekaligus. Untuk {n} jam, prediksi "
              "disambung secara rekursif sehingga galat bertambah makin jauh ke depan.",
        "en": "The model predicts {horizon} hours at a time. For {n} hours, predictions are "
              "chained recursively, so the error grows further into the future."},
    "dl_future": {"id": "Unduh prediksi ke depan (CSV)", "en": "Download forecast (CSV)"},
    "dl_future_file": {"id": "prediksi_ke_depan.csv", "en": "forecast.csv"},
    "save_title": {"id": "Simpan model hasil pelatihan", "en": "Save the trained models"},
    "save_note": {
        "id": "Taruh file ini di folder app/models/ agar bisa dimuat tanpa melatih ulang.",
        "en": "Put these files in the app/models/ folder to load them without retraining."},

    # Nama kolom pada tabel dan CSV
    "csv_time": {"id": "waktu", "en": "time"},
    "csv_actual": {"id": "aktual", "en": "actual"},
    "csv_prediction": {"id": "prediksi_{model}", "en": "prediction_{model}"},
}


def translate(key: str, lang: str = DEFAULT_LANG, **values) -> str:
    """Teks untuk `key` dalam bahasa `lang`; {nama} di dalam teks diisi dari `values`."""
    text = TEXT[key][lang]
    return text.format(**values) if values else text
