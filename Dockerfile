FROM python:3.12-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# app/ sudah memuat app.py, api.py, core.py, dan models/. Folder data/ sengaja tidak disalin.
COPY app/ app/

# 8501 = Streamlit (default), 8000 = API FastAPI (lihat README)
EXPOSE 8501 8000
CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
