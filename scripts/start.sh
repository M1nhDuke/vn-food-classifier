#!/usr/bin/env bash
# Run FastAPI and Streamlit in one container (one Render web service).
# Streamlit gets the public $PORT; the API listens on 8000 and the UI calls it at API_URL.
# If either process exits, stop the container so the host restarts it.
set -u

uvicorn api.main:app --host 0.0.0.0 --port 8000 &
streamlit run app/streamlit_app.py --server.port "${PORT:-8501}" --server.address 0.0.0.0 \
  --server.headless true --browser.gatherUsageStats false --server.maxUploadSize 10 &

trap 'kill $(jobs -p) 2>/dev/null' TERM INT
wait -n
code=$?
kill $(jobs -p) 2>/dev/null
exit "$code"
