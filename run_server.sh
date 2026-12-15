#!/bin/bash
# Watchdog: keep the Flask server alive; auto-restart on crash.
cd "$(dirname "$0")"
PORT=${PORT:-5001}

# ---- Dua checkpoint T5 yang dibaca terpisah per stage ----
# [4] LONG  summary -> dibaca oleh t5_stage.py      (sudah ada)
export T5_LONG_MODEL_PATH="${T5_LONG_MODEL_PATH:-./my-t5-model}"
# [5] SHORT summary -> dibaca oleh t5_short_stage.py (checkpoint best short)
export T5_SHORT_MODEL_PATH="${T5_SHORT_MODEL_PATH:-./my-t5-model-short}"
# Input T5 mengikuti inputs_length di config.json (1024); output mengikuti
# generation_config.json. Single-pass truncate, tanpa chunking.

while true; do
  echo "[watchdog $(date '+%H:%M:%S')] starting server on port $PORT ..."
  PORT=$PORT ./venv/bin/python app.py >> server.log 2>&1
  code=$?
  echo "[watchdog $(date '+%H:%M:%S')] server exited with code $code, restarting in 3s ..."
  sleep 3
done
