#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Starting FastAPI on http://127.0.0.1:8000"
uvicorn api_server:app --host 127.0.0.1 --port 8000 --reload &
API_PID=$!

cleanup() {
  echo "Stopping services..."
  kill "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Starting Streamlit on http://127.0.0.1:8501"
streamlit run "$ROOT_DIR/frontend/streamlit_app.py"
