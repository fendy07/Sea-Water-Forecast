🇬🇧 English · [🇮🇩 Bahasa Indonesia](README.md)

# Sea Tide Water Level Forecast for Ancol Beach, Jakarta (hourly) with LSTM & GRU — Streamlit

An application for univariate time-series forecasting of hourly water levels (e.g. `Dataset_Pasut_2020-2022_rev.xlsx`,
column `Water level`). Data is read from the `data/` folder if present, or uploaded by the user
(xlsx/xls/csv), so the application does not depend on the original file.

## Folder structure

```
Sea-Water-Forecast/
├── app/
│   ├── api.py            # REST API (FastAPI) for forecasts
│   ├── app.py            # Streamlit application (data, preprocessing, train/load models, charts, metrics, forecast)
│   ├── core.py           # Core functions and folder locations, shared by app.py and train.py
│   ├── i18n.py           # Interface text in Indonesian and English
│   ├── templates/        # template_data.xlsx / .csv for trying file upload
│   └── models/           # model_lstm.keras, model_gru.keras, meta.json
├── data/                 # Dataset (xlsx/xls/csv)
├── notebook/             # Exploration notebooks (optional)
├── train.py              # Training outside Streamlit
├── requirements.txt      # Dependencies
└── Dockerfile
```

The flow is: `data/` → `train.py` → `app/models/` → `app/app.py`.

## Running locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt       # on macOS, replace tensorflow-cpu with tensorflow
streamlit run app/app.py
```

Open `http://localhost:8501`, then:

1. **Data**: choose a file from the `data/` folder or upload one, select the sheet (if Excel), and select the date/time column and the water level column.
   If the date and the hour are in separate columns, fill in *Separate hour column*. No data? Choose *Synthetic sample data*.
2. **Preprocessing**: data is sorted by time, duplicate timestamps are averaged, the data is resampled to hourly
   (missing hours are inserted), and missing values are filled (time interpolation / forward fill / drop rows).
   Two options matter most for the Ancol tide data:
   - *Treat values of exactly 0 as missing* (on by default): 0.000 values in the original file come from offline sensors.
   - *Longest gap to fill* (default 24 hours): longer gaps are not filled with a straight line; windows that cross them are removed from training/testing.
3. **Model**: choose *Train in the app* (LSTM, GRU, or both to compare), set the lookback,
   horizon, split shares, and hyperparameters, then click **Train model**.
   Or choose *Load saved model* and upload `meta.json` + the `.keras` file(s).
4. Check the **Evaluation on test data** tab (metrics and actual vs. predicted charts) and the
   **Forecast** tab (predictions N hours after the last data point, downloadable as CSV).

### Data template for file upload

To try file upload, choose **Upload file** under *Data source*, then download the XLSX or CSV template from the sidebar
(also in [app/templates/](app/templates/)). It holds 720 rows of real hourly tide data (2–31 May 2022):

| Time | Water level |
|---|---|
| hourly timestamp, e.g. `2022-05-02 00:00:00` | water level (number), in the same unit as the training data |

To use your own data, replace the rows and keep both column names. The application needs at least 300 rows;
the API needs at least 72 hours. Metrics computed from the template are for trying things out only, not a measure of model performance.

### Interface language

Choose *Bahasa Indonesia* (default) or *English* in the **Bahasa / Language** menu at the top of the sidebar.
Settings and training results are kept when the language changes. Column names and the names of downloaded CSV files follow
the selected language. All text is in `app/i18n.py`; to add a language, add its code to `LANGUAGES`
and a translation for each key in `TEXT`.

## Training models outside the application (recommended for the full 2020–2022 data)

```bash
python train.py --epochs 60 --patience 8      # uses the file in the data/ folder automatically
# other file: --data data/file_name.xlsx   |   synthetic data: --synthetic
# other options: --out other_folder --time-col Date --value-col "Water Level" --hour-col Hour --models LSTM GRU --lookback 72 --horizon 24
```

Results are saved in `app/models/` (this overwrites older models; use `--out` to save elsewhere): `model_lstm.keras`, `model_gru.keras`, `meta.json` (scaler parameters,
lookback, horizon), and `metrics.json`. If that folder contains `.keras` files, the application automatically
opens *Load saved model* mode, so there is no need to retrain.

## API (FastAPI)

`app/api.py` serves forecasts over HTTP using the models in `app/models/`, with the same preprocessing as the
application (zero values and long gaps).

```bash
uvicorn api:app --app-dir app --port 8000
```

Interactive documentation (you can try requests in the browser): `http://127.0.0.1:8000/docs`

| Endpoint | Purpose |
|---|---|
| `GET /health` | Server status and loaded models |
| `GET /models` | Lookback, horizon, training data range, and test metrics |
| `POST /forecast` | Forecast from JSON data |
| `POST /forecast/file` | Forecast from an uploaded `.csv`/`.xlsx`/`.xls` file (max. 10 MB) |

Upload a file (in PowerShell use `curl.exe`):

```bash
curl -F "file=@data/Dataset_Pasut_2020-2022_rev.xlsx" -F model=LSTM -F hours=72 http://127.0.0.1:8000/forecast/file
```

Optional fields: `sheet`, `time_col`, `hour_col`, `value_col`.

Try it with the template:

```bash
curl -F "file=@app/templates/template_data.csv" -F hours=24 http://127.0.0.1:8000/forecast/file
```

Example body for `POST /forecast`. Real data must cover at least 72 hours (the *lookback*); only two points are
shown here to illustrate the shape:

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

`time` is local time without a time zone, and `value` may be `null`. The response contains `data_end`,
`forecast` (a list of `time` and `value`), and `warnings`, for example when part of the input was interpolated
or the units look different from the training data. Error and warning messages are in Indonesian.

Models are loaded when the server starts, so restart it after retraining. The API has **no authentication**;
do not expose it to the internet without protection in front of it.

With Docker:

```bash
docker run -p 8000:8000 sea-water-forecast uvicorn api:app --app-dir app --host 0.0.0.0 --port 8000
```

## How it works (summary)

1. **Chronological split** (no shuffling): train 70%, validation 15%, test 15% (adjustable).
2. **MinMax scaling** is *fitted* on the training data only, so no information leaks into the test set:
   $x' = \dfrac{x - x_{min}}{x_{max} - x_{min}}$. The scaler parameters are stored in `meta.json` (no pickle).
3. **Windowing**: from the series $x_1,\dots,x_T$, pairs are created:
   $X_i = (x_{i},\dots,x_{i+L-1})$ and $y_i = (x_{i+L},\dots,x_{i+L+H-1})$,
   where $L$ = lookback and $H$ = horizon.
4. **Model**: `Input(L,1) → LSTM/GRU(units) [× 1–2 layers] → Dropout → Dense(H)`.
   MSE loss, Adam optimizer, *early stopping* on `val_loss` (the best weights are restored).
5. **Evaluation** on the original scale (after inverse scaling):
   - $MAE = \frac{1}{n}\sum|y-\hat y|$
   - $RMSE = \sqrt{\frac{1}{n}\sum(y-\hat y)^2}$
   - $MAPE = \frac{100\%}{n}\sum\left|\frac{y-\hat y}{y}\right|$ (points with $y=0$ are ignored)
   - $R^2 = 1 - \frac{\sum(y-\hat y)^2}{\sum(y-\bar y)^2}$

   Metrics are shown for all horizon steps and for $t+1$ only, plus an RMSE-per-step chart.
6. **Forecast**: the last $L$ points → predict $H$ hours → append to the window → repeat
   until N hours are reached (recursive, block by block). Errors grow the further ahead the forecast goes.

MAPE note: if the water level is measured against a datum so that some values are near 0 or negative,
MAPE can become very large. Use MAE/RMSE as the main reference.

## Running with Docker

```bash
docker build -t sea-water-forecast .
docker run -p 8501:8501 sea-water-forecast
```

The `data/` folder is not included in the image; upload data through the application, or add `-v "./data:/srv/data"`.

## Deploying to Streamlit Community Cloud

1. Put the `app/` folder and `requirements.txt` in a GitHub repository.
   Do not upload data that must not be shared; a public repository can be seen by anyone.
2. At <https://share.streamlit.io>, choose **Create app**, then select the repository, branch, and `app/app.py`.
3. Under **Advanced settings**, choose Python 3.11 or 3.12 (safe for TensorFlow).
4. Tips:
   - CPU on Community Cloud is small. For 3 years of data (~26 thousand hours), train with `train.py` on a laptop
     or in Colab and commit the `app/models/` folder, or use *Use the last N days* in the application.
   - `tensorflow-cpu` is smaller than `tensorflow`, so installation is faster.
   - Training results from the application are kept per session; if the app sleeps or restarts, download the model
     (`meta.json` + `.keras`) from the *Forecast* tab so you can load it again later.

## Results on the real data (Dataset_Pasut_2020-2022_rev.xlsx, tested 28 Dec 2026)

File contents: sheet `Pasut`, columns `Time` and `Water level` (text with decimal commas), 25,960 rows,
1 Jan 2020 to 12 Dec 2022. Findings: 2,135 exact duplicate rows (Mar–Jun 2021), 345 rows whose minutes are not :00,
2,458 zero values (including all of May 2020), and sparse data in Jul–Sep 2022 (longest gap about 13 days).

Settings: application defaults (lookback 72, horizon 24, 64 units, 1 layer, batch 128, split 70/15/15).
Test = 4 Jul to 11 Dec 2022, 2,020 windows. Metrics are averaged over 24 steps, in the same units as the data:

| Model | Max. epochs | MAE | RMSE | MAPE | R2 |
| --- | --- | --- | --- | --- | --- |
| Baseline (value 24 hours earlier) | – | 0.086 | 0.112 | 6.2% | 0.814 |
| LSTM | 15 | 0.088 | 0.112 | 6.6% | 0.816 |
| GRU | 15 | 0.083 | 0.106 | 6.2% | 0.835 |
| LSTM | 60 (early stopping) | 0.073 | 0.095 | 5.4% | 0.868 |
| GRU | 60 (early stopping) | 0.076 | 0.099 | 5.7% | 0.856 |

With 15 epochs, the models are only on par with the simple baseline; training longer (`train.py --epochs 60
--patience 8`) gives better results. The 60-epoch models are saved in `app/models/`,
so the application opens *Load saved model* mode directly. Without discarding zero values and long gaps, the model's R2 drops to 0.60–0.64.

## Tests performed

With synthetic hourly tide data for 2020–2022 (components M2, S2, K1, O1 + noise, 1% missing values):

- `train.py` (LSTM & GRU, 15 epochs) runs without errors; about 50 seconds per model on a 4-core CPU.
- `app.py` was tested headless (Streamlit AppTest): train mode, load-model mode from `models/`, switching views
  without retraining, and downloads. The `streamlit run` server also starts successfully.
- CSV reading with separate date/hour columns, decimal commas, `;` separators, shuffled rows, and duplicate timestamps.

- Real data: `train.py` and `app.py` (Streamlit AppTest) run without errors on the file above.
