# Peringkasan Podcast Politik Indonesia

Aplikasi Flask untuk meringkas podcast politik berbahasa Indonesia.
Input berupa **teks transkrip** atau **file audio**; output berupa **ringkasan panjang** dan **ringkasan pendek**.

```
audio ──► [1] Transkripsi (Groq Whisper) ──┐
                                           ▼
teks ─────────────────────────────► [2] Preprocessing
                                           ▼
                                   [3] IndoBERT: pilih kalimat salient
                                           ▼
                              ┌────────────┴────────────┐
                              ▼                         ▼
                     [4] T5 long summary       [5] T5 short summary
```

Ringkasan panjang dan pendek dibuat dari **kalimat salient yang sama**.

---

## Daftar isi

1. [Tahapan & model](#tahapan--model)
2. [Struktur folder](#struktur-folder)
3. [Persiapan](#persiapan)
4. [Menjalankan](#menjalankan)
5. [Akses publik dengan ngrok](#akses-publik-dengan-ngrok)
6. [Konfigurasi](#konfigurasi)
7. [Endpoint API](#endpoint-api)
8. [Detail model T5](#detail-model-t5)
9. [Mengganti checkpoint](#mengganti-checkpoint)
10. [Catatan & batasan](#catatan--batasan)

---

## Tahapan & model

| Tahap | File | Model / proses |
|---|---|---|
| [1] Transkripsi | `whisper_stage.py` | Groq API `whisper-large-v3`; audio dikompres dulu dengan ffmpeg |
| [2] Preprocessing | `preprocessing.py` | Pembersihan transkrip + segmentasi kalimat |
| [3] Salient classifier | `indobert_stage.py` | `gabywayne/indobert-saliency` (fine-tune `indobenchmark/indobert-base-p1`) |
| [4] T5 long | `t5_stage.py` | `gabywayne/my-t5-model` (fine-tune `cahya/t5-base-indonesian-summarization-cased`) |
| [5] T5 short | `t5_short_stage.py` | `gabywayne/my-t5-model-short` (checkpoint `T5_Extractive_6Combination_MaxOuput200`) |

Semua model dimuat **sekali saat startup** dari Hugging Face Hub dan dijalankan di **CPU**.

**[1] Transkripsi**
1. Audio dikonversi ffmpeg ke **mono 16 kHz Opus 24 kbps** (± 11 MB per jam audio), supaya muat di batas upload Groq free tier (25 MB).
2. File hasil kompres dikirim ke Groq, lalu dihapus setelah selesai.

**[2] Preprocessing**
- Normalisasi unicode dan penyeragaman nama entitas (partai, tokoh).
- Hapus blok teks yang terulang, *stutter* ASR, kata pengisi, serta frasa salam/intro/outro/promo.
- Segmentasi kalimat: kalimat > 60 kata dipecah menjadi potongan ± 40 kata; kalimat < 4 kata dibuang.

**[3] IndoBERT**
- Klasifikasi biner per kalimat (`salient` / `nonsalient`), `max_length` 512.
- Aturan *balancing-half*: kalau semua kalimat terprediksi salient dan jumlahnya ≥ 6, hanya separuh kalimat dengan probabilitas tertinggi yang dipakai.

---

## Struktur folder

```
App/
├── app.py                 # Flask: /, /start, /status, /result, /health
├── whisper_stage.py       # [1] kompres audio (ffmpeg) + transkripsi (Groq)
├── preprocessing.py       # [2] pembersihan + segmentasi kalimat
├── indobert_stage.py      # [3] salient classifier
├── t5_stage.py            # [4] T5 long
├── t5_short_stage.py      # [5] T5 short
├── templates/
│   └── index.html         # UI: 1 kotak input, 2 tab output (panjang & pendek)
├── requirements.txt
├── .env                   # API key (TIDAK di-commit)
├── .env.example           # template .env (di-commit)
└── .gitignore             # berisi .env
```

Folder model tidak perlu ada di project; model diunduh otomatis dari Hugging Face Hub saat startup pertama, lalu disimpan di cache.

---

## Persiapan

### 1. Python & library

```powershell
pip install -r requirements.txt
```

> ⚠️ Kalau `requirements.txt` memakai `torch==2.6.0+cpu` (versi server), jangan
> install di environment lokal yang memakai torch CUDA. Torch-nya akan
> terganti ke versi CPU.

### 2. ffmpeg (wajib)

ffmpeg harus ada di `PATH` dan mendukung encoder `libopus`.

```powershell
ffmpeg -hide_banner -encoders | findstr opus   # harus muncul "libopus"
```

Windows: download *release essentials* dari https://www.gyan.dev/ffmpeg/builds/, extract, lalu tambahkan folder `bin` ke PATH user.

### 3. File `.env`

Buat `.env` di folder yang sama dengan `app.py`:

```
GROQ_API_KEY=gsk_...
HF_TOKEN=hf_...        # hanya perlu kalau repo model di Hugging Face private
```

`app.py` memanggil `load_dotenv()` di baris paling atas, jadi isi `.env` otomatis terbaca. Pastikan `.env` tercantum di `.gitignore`.

Cek `.env` terbaca (tanpa menampilkan isi key):

```powershell
python -c "from dotenv import dotenv_values as d; print({k: len(v or '') for k, v in d('.env').items()})"
```

---

## Menjalankan

```powershell
cd "C:\Pre-Thesis (Code)\Code\App"
python app.py
```

Buka http://localhost:5001. Startup pertama lebih lama karena model diunduh dari Hugging Face Hub.

Cek status:

```powershell
curl.exe -s http://localhost:5001/health
```

---

## Akses publik dengan ngrok

App tetap berjalan di laptop; ngrok membuat terowongan dari internet ke `localhost:5001`.

**Setup (sekali):**

```powershell
ngrok config add-authtoken <token dari dashboard.ngrok.com>
```

**Setiap kali menjalankan** (butuh 2 terminal):

| Terminal 1 | Terminal 2 |
|---|---|
| `python app.py` | `ngrok http 5001` |

URL publik ada di baris **Forwarding** (`https://<nama>.ngrok-free.dev`). URL ini tetap sama di akun free, tapi namanya tidak bisa dipilih. Pengunjung akan melihat halaman peringatan ngrok sekali; klik **Visit Site**.

Dashboard request lokal: http://127.0.0.1:4040

> Laptop, `app.py`, dan ngrok harus tetap menyala selama link dipakai.
> Siapa pun yang punya link bisa memakai kuota Groq, jadi bagikan seperlunya.

---

## Konfigurasi

Semua variabel dibaca lewat `os.getenv`; isi di `.env` kalau ingin mengganti default.

| Variabel | Default | Keterangan |
|---|---|---|
| `GROQ_API_KEY` | — | **Wajib.** API key Groq |
| `HF_TOKEN` | — | Hanya kalau repo model private |
| `WHISPER_MODEL_SIZE` | `whisper-large-v3` | Model Whisper di Groq; alternatif `whisper-large-v3-turbo` (lebih cepat, kurang akurat) |
| `INDOBERT_MODEL_PATH` | `gabywayne/indobert-saliency` | Repo HF atau path folder lokal |
| `T5_MODEL_PATH` | `gabywayne/my-t5-model` | Checkpoint T5 long |
| `T5_SHORT_MODEL_PATH` | `gabywayne/my-t5-model-short` | Checkpoint T5 short |
| `PORT` | `5001` | Port web |

Batas upload audio diatur di `app.py` lewat `MAX_CONTENT_LENGTH` (100 MB).

---

## Endpoint API

| Method | Endpoint | Keterangan |
|---|---|---|
| `GET` | `/` | Halaman UI |
| `POST` | `/start` | Mulai job. Teks: JSON `{"text": "..."}` dengan `?kind=text` (min. ± 30 kata). Audio: `multipart/form-data` field `file` |
| `GET` | `/status/<job_id>` | Status ringan untuk polling (tanpa transkrip penuh) |
| `GET` | `/result/<job_id>` | Seluruh data job, termasuk transkrip |
| `GET` | `/health` | Status model dan konfigurasi |

Format audio yang diterima: `mp3`, `wav`, `m4a`, `ogg`, `flac`, `webm`.

Status job: `queued` → (`transcribing` → `transcribed` →) `processing` → `done` / `error`.

Job diproses **satu per satu** (1 worker + lock). Job yang masuk bersamaan menunggu di antrean.

---

## Detail model T5

| Model | `inputs_length` | `max_length` output | `num_beams` |
|---|---:|---:|---:|
| Long | 1024 | 500 | 4 |
| Short | 1024 | 200 | 4 |

- Kalimat salient digabung lalu **langsung** masuk T5. Teks yang lebih dari 1024 token **dipotong** (`truncation=True`); tidak ada chunking.
- Jumlah token yang terpotong dilaporkan di `/status` (`t5_truncated_tokens`, `method`).
- Batas input dibaca dari `config.json`; pengaturan output dari `generation_config.json` di repo masing-masing model. Mengubah config short tidak memengaruhi long.

**Checkpoint short** adalah hasil training `T5_Extractive_6Combination_MaxOuput200` (best global step 40, eval ROUGE-L 18.32). Bobotnya **berbeda** dari long (SHA-256 `c759dabf…119a91` vs `a5c99a50…820cb7`).

**Kalau model short gagal dimuat**, ringkasan panjang tetap berjalan normal. Kotak ringkasan pendek menampilkan teks `[PLACEHOLDER]`, dan `/health` menampilkan `t5_short_status: "error"` beserta alasannya.

---

## Mengganti checkpoint

**Opsi A, lewat Hugging Face Hub:** upload checkpoint baru ke repo model (misalnya `gabywayne/my-t5-model-short`), lalu restart `app.py`.

**Opsi B, folder lokal:** isi env var dengan path folder.

```
T5_SHORT_MODEL_PATH=C:\path\ke\t5-short
```

Isi folder checkpoint T5 minimal:

```
config.json              # wajib
generation_config.json   # disarankan (max_length, num_beams, dst.)
model.safetensors        # wajib (atau pytorch_model.bin)
spiece.model             # wajib (tokenizer T5)
tokenizer.json
tokenizer_config.json
special_tokens_map.json
```

Kalau hasil training tidak menyertakan `config.json` / tokenizer, salin dari checkpoint T5 long; arsitektur dan vocab-nya sama.

Setelah restart, cek `/health` → `t5_short_loaded: true`, `t5_short_status: "ok"`.

---

## Catatan & batasan

- **RAM:** ketiga model dimuat bersamaan di CPU (bobot ± 2,2 GB: T5 long 850 MB, T5 short 850 MB, IndoBERT 497 MB). Siapkan RAM kosong minimal ± 3–4 GB.
- **Groq:** batas file 25 MB per request (free tier); kuota dihitung dari **durasi** audio, bukan ukuran file.
- **Kompres audio:** pada uji 1 episode, Opus 24 kbps menghasilkan transkrip dengan jumlah kata hampir sama dengan audio asli (1277 vs 1278 kata). Perbedaannya didominasi kata pengisi dan ejaan; beberapa nama entitas bisa berbeda (mis. PKB → PKP), begitu juga pada transkrip dari audio asli.
- **Konsistensi dengan eksperimen:** dataset skripsi ditranskrip dengan Whisper large-v3 dari audio asli. Transkripsi di aplikasi ini memakai Groq + audio terkompresi, jadi hasilnya tidak identik dengan transkrip dataset.