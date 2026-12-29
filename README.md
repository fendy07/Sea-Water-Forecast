# Prediksi Pasang Surut Air Laut Pada Pantai Ancol Jakarta (per jam) dengan LSTM & GRU — Streamlit

🇮🇩 Bahasa Indonesia · [🇬🇧 English](README.en.md)

Aplikasi untuk peramalan deret waktu univariat tinggi muka air (mis. `Dataset_Pasut_2020-2022_rev.xlsx`,
kolom `Water level`, per jam). Data dibaca dari folder `data/` jika ada, atau diunggah sendiri oleh
pengguna (xlsx/xls/csv), jadi aplikasi tidak bergantung pada file asli.

## Struktur folder

```
Sea-Water-Forecast/
├── app/
│   ├── api.py            # REST API (FastAPI) untuk prediksi
│   ├── app.py            # Aplikasi Streamlit (data, praproses, latih/muat model, grafik, metrik, prediksi)
│   ├── core.py           # Fungsi inti dan lokasi folder, dipakai bersama app.py dan train.py
│   ├── i18n.py           # Teks antarmuka Bahasa Indonesia dan Inggris
│   ├── templates/        # template_data.xlsx / .csv untuk mencoba unggah file
│   └── models/           # model_lstm.keras, model_gru.keras, meta.json
├── data/                 # Dataset (xlsx/xls/csv)
├── notebook/             # Notebook eksplorasi (opsional)
├── train.py              # Pelatihan di luar Streamlit
├── requirements.txt      # Dependensi
└── Dockerfile
```

Alurnya: `data/` → `train.py` → `app/models/` → `app/app.py`.

## Menjalankan secara lokal

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt       # di macOS ganti tensorflow-cpu dengan tensorflow
streamlit run app/app.py
```

Buka `http://localhost:8501`, lalu:

1. **Data**: pilih file dari folder `data/` atau unggah file, pilih sheet (jika Excel), pilih kolom tanggal/waktu dan kolom tinggi muka air.
   Jika tanggal dan jam ada di kolom terpisah, isi *Kolom jam terpisah*. Tidak punya data? Pilih *Data contoh sintetis*.
2. **Praproses**: data diurutkan menurut waktu, waktu ganda dirata-rata, di-resample per jam
   (jam yang hilang disisipkan), lalu nilai hilang diisi (interpolasi waktu / forward fill / buang).
   Dua opsi penting untuk data pasut Ancol:
   - *Anggap nilai tepat 0 sebagai data hilang* (default aktif): nilai 0,000 di file asli adalah sensor mati.
   - *Isi celah hilang maks.* (default 24 jam): celah yang lebih panjang tidak diisi garis lurus; jendela
     yang melewatinya dibuang dari latih/uji.
3. **Model**: pilih *Latih di aplikasi* (LSTM, GRU, atau keduanya untuk dibandingkan), atur lookback,
   horizon, proporsi split, dan hiperparameter, lalu klik **Latih model**.
   Atau pilih *Muat model tersimpan* lalu unggah `meta.json` + file `.keras`.
4. Lihat tab **Evaluasi pada data test** (metrik dan grafik aktual vs prediksi) dan
   **Prediksi ke depan** (prediksi N jam setelah data terakhir, bisa diunduh CSV).

### Template data untuk unggah file

Ingin mencoba unggah file? Pilih **Unggah file** di *Sumber data*, lalu unduh template XLSX atau CSV dari sidebar
(juga ada di [app/templates/](app/templates/)). Isinya 720 baris data pasut asli per jam (2–31 Mei 2022):

| Time | Water level |
|---|---|
| waktu, per jam, mis. `2022-05-02 00:00:00` | tinggi muka air (angka), satuan sama dengan data latih |

Untuk memakai data sendiri, ganti isinya dan pertahankan nama kedua kolom. Aplikasi butuh minimal 300 baris;
API butuh minimal 72 jam. Metrik yang muncul dari data template hanya untuk percobaan, bukan ukuran kinerja model.

### Bahasa antarmuka

Pilih *Bahasa Indonesia* (default) atau *English* di menu **Bahasa / Language** di bagian atas sidebar.
Pengaturan dan hasil pelatihan tidak hilang saat bahasa diganti. Nama kolom dan nama file CSV unduhan ikut
bahasa yang dipilih. Semua teks ada di `app/i18n.py`; untuk menambah bahasa, tambahkan kodenya di `LANGUAGES`
dan terjemahannya di setiap kunci `TEXT`.

## Melatih model di luar aplikasi (disarankan untuk data penuh 2020–2022)

```bash
python train.py --epochs 60 --patience 8      # otomatis memakai file di folder data/
# file lain: --data data/nama_file.xlsx   |   data sintetis: --synthetic
# opsi lain: --out folder_lain --time-col Date --value-col "Water Level" --hour-col Jam --models LSTM GRU --lookback 72 --horizon 24
```

Hasilnya di folder `app/models/` (menimpa model lama; pakai `--out` untuk menyimpan di tempat lain): `model_lstm.keras`, `model_gru.keras`, `meta.json` (parameter scaler,
lookback, horizon), dan `metrics.json`. Jika folder itu berisi file `.keras`, aplikasi otomatis
membuka mode *Muat model tersimpan* sehingga tidak perlu melatih ulang.

## API (FastAPI)

`app/api.py` menyediakan prediksi lewat HTTP memakai model di `app/models/`, dengan praproses yang sama
dengan aplikasi (nilai 0 dan celah panjang).

```bash
uvicorn api:app --app-dir app --port 8000
```

Dokumentasi interaktif (bisa dicoba langsung di browser): `http://127.0.0.1:8000/docs`

| Endpoint | Fungsi |
|---|---|
| `GET /health` | Status server dan model yang dimuat |
| `GET /models` | Lookback, horizon, rentang data latih, dan metrik test |
| `POST /forecast` | Prediksi dari data JSON |
| `POST /forecast/file` | Prediksi dari file `.csv`/`.xlsx`/`.xls` yang diunggah (maks. 10 MB) |

Unggah file (di PowerShell pakai `curl.exe`):

```bash
curl -F "file=@data/Dataset_Pasut_2020-2022_rev.xlsx" -F model=LSTM -F hours=72 http://127.0.0.1:8000/forecast/file
```

Isian opsional: `sheet`, `time_col`, `hour_col`, `value_col`.

Mencoba dengan template:

```bash
curl -F "file=@app/templates/template_data.csv" -F hours=24 http://127.0.0.1:8000/forecast/file
```

Contoh isi `POST /forecast`. Data asli harus mencakup minimal 72 jam (sepanjang *lookback*); di sini hanya dua
titik untuk menunjukkan bentuknya:

```json
{
  "model": "GRU",
  "hours": 24,
  "data": [
    {"time": "2022-12-12T21:00:00", "value": 1.12},
    {"time": "2022-12-12T22:00:00", "value": 1.05}
  ]
}
```

`time` adalah waktu setempat tanpa zona waktu, dan `value` boleh `null`. Jawabannya berisi `data_end`,
`forecast` (daftar `time` dan `value`), serta `warnings`, misalnya jika sebagian input diisi interpolasi atau
satuannya tampak berbeda dari data latih.

Model dimuat saat server dinyalakan, jadi nyalakan ulang setelah melatih ulang. API ini **tidak punya
autentikasi**; jangan dibuka ke internet tanpa pengaman di depannya.

Dengan Docker:

```bash
docker run -p 8000:8000 sea-water-forecast uvicorn api:app --app-dir app --host 0.0.0.0 --port 8000
```

## Cara kerja (ringkas)

1. **Split kronologis** (tanpa acak): train 70%, validasi 15%, test 15% (bisa diubah).
2. **MinMax scaling** di-*fit* hanya pada data train agar tidak bocor ke test:
   $x' = \dfrac{x - x_{min}}{x_{max} - x_{min}}$. Parameter scaler disimpan di `meta.json` (tanpa pickle).
3. **Windowing**: dari deret $x_1,\dots,x_T$ dibuat pasangan
   $X_i = (x_{i},\dots,x_{i+L-1})$ dan $y_i = (x_{i+L},\dots,x_{i+L+H-1})$,
   dengan $L$ = lookback dan $H$ = horizon.
4. **Model**: `Input(L,1) → LSTM/GRU(units) [× 1–2 layer] → Dropout → Dense(H)`.
   Loss MSE, optimizer Adam, *early stopping* pada `val_loss` (bobot terbaik dikembalikan).
5. **Evaluasi** pada skala asli (setelah inverse scaling):
   - $MAE = \frac{1}{n}\sum|y-\hat y|$
   - $RMSE = \sqrt{\frac{1}{n}\sum(y-\hat y)^2}$
   - $MAPE = \frac{100\%}{n}\sum\left|\frac{y-\hat y}{y}\right|$ (titik dengan $y=0$ diabaikan)
   - $R^2 = 1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$

   Metrik ditampilkan untuk semua langkah horizon dan untuk $t+1$ saja, plus grafik RMSE per langkah.
6. **Prediksi ke depan**: $L$ titik terakhir → prediksi $H$ jam → disambung ke jendela → diulang
   sampai N jam (rekursif per blok). Galat makin besar semakin jauh ke depan.

Catatan MAPE: jika tinggi muka air diukur terhadap datum sehingga ada nilai mendekati 0 atau negatif,
MAPE bisa sangat besar. Gunakan MAE/RMSE sebagai acuan utama.

## Menjalankan dengan Docker

```bash
docker build -t sea-water-forecast .
docker run -p 8501:8501 sea-water-forecast
```

Folder `data/` tidak ikut masuk image; unggah data lewat aplikasi, atau tambahkan `-v "./data:/srv/data"`.

## Deployment ke Streamlit Community Cloud

1. Taruh folder `app/` dan `requirements.txt` di repository GitHub.
   Jangan unggah data yang tidak boleh dibagikan; repo publik bisa dilihat siapa saja.
2. Di <https://share.streamlit.io> pilih **Create app**, arahkan ke repo, branch, dan `app/app.py`.
3. Di **Advanced settings** pilih Python 3.11 atau 3.12 (aman untuk TensorFlow).
4. Tips:
   - CPU di Community Cloud kecil. Untuk data 3 tahun (~26 ribu jam), latih dengan `train.py` di laptop
     atau Colab lalu commit folder `app/models/`, atau di aplikasi gunakan *Pakai N hari terakhir*.
   - `tensorflow-cpu` lebih kecil dari `tensorflow` sehingga instalasi lebih cepat.
   - Hasil pelatihan di aplikasi disimpan per sesi; jika aplikasi tidur/restart, unduh model
     (`meta.json` + `.keras`) dari tab *Prediksi ke depan* agar bisa dimuat lagi.

## Hasil pada data asli (Dataset_Pasut_2020-2022_rev.xlsx, diuji 28 Des 2026)

Isi file: sheet `Pasut`, kolom `Time` dan `Water level` (teks dengan desimal koma), 25.960 baris,
1 Jan 2020 s.d. 12 Des 2022. Temuan: 2.135 baris ganda persis (Mar–Jun 2021), 345 baris dengan menit
bukan :00, 2.458 nilai 0 (termasuk seluruh Mei 2020), dan data jarang Jul–Sep 2022 (celah terpanjang ±13 hari).

Pengaturan: default aplikasi (lookback 72, horizon 24, 64 unit, 1 layer, batch 128, split 70/15/15).
Test = 4 Jul s.d. 11 Des 2022, 2.020 jendela. Metrik rata-rata 24 langkah, satuan sama dengan data:

| Model | Epoch maks. | MAE | RMSE | MAPE | R2 |
| ---|---|---|---|---|---|
| Baseline (nilai 24 jam lalu) | – | 0,086 | 0,112 | 6,2% | 0,814 |
| LSTM | 15 | 0,088 | 0,112 | 6,6% | 0,816 |
| GRU | 15 | 0,083 | 0,106 | 6,2% | 0,835 |
| LSTM | 60 (early stopping) | 0,073 | 0,095 | 5,4% | 0,868 |
| GRU | 60 (early stopping) | 0,076 | 0,099 | 5,7% | 0,856 |

Dengan 15 epoch, model baru setara dengan baseline sederhana; latih lebih lama (`train.py --epochs 60
--patience 8`) memberi hasil yang lebih baik. Model 60 epoch ini sudah disimpan di folder `app/models/`,
jadi aplikasi langsung membuka mode *Muat model tersimpan*. Tanpa membuang nilai 0 dan celah panjang, R2 model turun ke 0,60–0,64.

## Uji yang sudah dilakukan

Dengan data pasang surut sintetis per jam 2020–2022 (komponen M2, S2, K1, O1 + noise, 1% nilai hilang):

- `train.py` (LSTM & GRU, 15 epoch) berjalan tanpa error; ±50 detik per model di CPU 4 inti.
- `app.py` diuji headless (Streamlit AppTest): mode latih, mode muat model dari `models/`, ganti tampilan
  tanpa melatih ulang, unduhan. Server `streamlit run` juga berhasil start.
- Pembacaan CSV dengan tanggal/jam terpisah, desimal koma, pemisah `;`, baris acak, dan waktu ganda.

- Data asli: `train.py` dan `app.py` (Streamlit AppTest) berjalan tanpa error pada file di atas.
