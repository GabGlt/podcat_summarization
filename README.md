# Peringkasan Podcast Politik Indonesia

Aplikasi Flask untuk meringkas podcast politik berbahasa Indonesia.
Input: **teks transkrip** atau **file audio**. Output: **ringkasan panjang** dan **ringkasan pendek**.

```
audio ─► [1] Groq Whisper ─┐
                           ▼
teks ─────────────► [2] Preprocessing ─► [3] IndoBERT (kalimat salient)
                                                   │
                                     ┌─────────────┴─────────────┐
                                     ▼                           ▼
                               [4] T5 long                 [5] T5 short
```

| Tahap | Model |
|---|---|
| [1] Transkripsi | Groq `whisper-large-v3` (audio dikompres dulu dengan ffmpeg) |
| [3] Salient classifier | `gabywayne/indobert-saliency` |
| [4] Ringkasan panjang | `gabywayne/my-t5-model` |
| [5] Ringkasan pendek | `gabywayne/my-t5-model-short` |

Model diunduh otomatis dari Hugging Face Hub saat startup dan dijalankan di CPU.

---

## Persiapan (sekali)

**1. Install library**
```powershell
pip install -r requirements.txt
```

**2. ffmpeg** harus ada di PATH dan mendukung `libopus`:
```powershell
ffmpeg -hide_banner -encoders | findstr opus
```

**3. Buat `.env`** di folder yang sama dengan `app.py` (pastikan `.env` ada di `.gitignore`):
```
GROQ_API_KEY=gsk_...
HF_TOKEN=hf_...      # hanya kalau repo model private
```

**4. ngrok** (untuk akses publik):
```powershell
ngrok config add-authtoken <token dari dashboard.ngrok.com>
```

---

## Menjalankan

**Terminal 1: app**
```powershell
cd "C:\Pre-Thesis (Code)\Code\App"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& "D:\Deep Learning\environments\deep_learning\Scripts\Activate.ps1"
python app.py
```
Tunggu sampai muncul `Running on http://127.0.0.1:5001`.

**Terminal 2: akses publik**
```powershell
ngrok http 5001
```

| | URL |
|---|---|
| Lokal | http://127.0.0.1:5001 |
| Publik | URL di baris **Forwarding** ngrok (`https://<nama>.ngrok-free.dev`) |

Matikan dengan **Ctrl+C** di kedua terminal.

---

## Konfigurasi (`.env`, opsional)

| Variabel | Default |
|---|---|
| `WHISPER_MODEL_SIZE` | `whisper-large-v3` |
| `INDOBERT_MODEL_PATH` | `gabywayne/indobert-saliency` |
| `T5_MODEL_PATH` | `gabywayne/my-t5-model` |
| `T5_SHORT_MODEL_PATH` | `gabywayne/my-t5-model-short` |
| `PORT` | `5001` |

---

## Catatan

- **Batas upload:** 100 MB (`MAX_CONTENT_LENGTH` di `app.py`). Audio dikompres ke Opus 24 kbps (± 11 MB per jam) supaya di bawah batas Groq 25 MB.
- **Antrean:** job diproses satu per satu.
- **T5:** input dipotong di 1024 token (tanpa chunking). Output maksimal 500 token (long) dan 200 token (short).
- **RAM:** ketiga model butuh ± 3–4 GB RAM kosong.
- **ngrok:** laptop, `app.py`, dan ngrok harus tetap menyala selama link dipakai. Siapa pun yang punya link bisa memakai kuota Groq.
- **Cek status:** `curl.exe -s http://localhost:5001/health`
