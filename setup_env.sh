#!/bin/bash
# Membuat ulang virtual environment untuk deploy_local.
# Pakai bila folder venv/ dihapus (menghemat ~1,3 GB).
set -e
cd "$(dirname "$0")"

PY=${PY:-/opt/homebrew/bin/python3.11}
$PY -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

echo ""
echo "Selesai. Jalankan server:"
echo "  ./run_server.sh"
echo "  # lalu buka http://localhost:5001"
