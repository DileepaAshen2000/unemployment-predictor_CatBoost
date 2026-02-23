# ─── Base Image ───────────────────────────────────────────────────────
FROM python:3.10-slim

# ─── Set working directory ────────────────────────────────────────────
WORKDIR /app

# ─── Install system dependencies ─────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# ─── Copy requirements first (for Docker layer caching) ──────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── Copy application files ──────────────────────────────────────────
COPY . .

# ─── Run model training & XAI analysis at build time ─────────────────
RUN python unemployment_predictor.py && python xai_analysis.py

# ─── Expose Streamlit port ───────────────────────────────────────────
EXPOSE 8501

# ─── Healthcheck ─────────────────────────────────────────────────────
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# ─── Run the Streamlit app ───────────────────────────────────────────
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
