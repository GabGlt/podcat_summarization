# deploy_local — Pipeline Summarization (lokal, GPU Apple/MPS)

Pipeline: Whisper large-v3 → preprocessing → IndoBERT → **[4] T5 long** + **[5] T5 short**.
Dua output dibuat dari **input salient yang sama**, masing-masing punya file stage sendiri.

| Tahap | Model dasar |
|---|---|
| [1] transkripsi | `faster-whisper` `large-v3` |
| [3] salient classifier | fine-tune dari `indobenchmark/indobert-base-p1` |
| [4] T5 long | `cahya/t5-base-indonesian-summarization-cased` (fine-tuned, `./my-t5-model`) |
| [5] T5 short | `T5_Extractive_6Combination_MaxOuput200` (fine-tuned, `./my-t5-model-short`) |

```
deploy_local/
├── app.py                        # Flask: /, /start, /status, /result, /health
├── whisper_stage.py              # [1] transkripsi audio
├── preprocessing.py              # [2] clean + segmentasi kalimat
├── indobert_stage.py             # [3] salient classifier
├── t5_stage.py                   # [4] T5 LONG  -> baca ./my-t5-model
├── t5_short_stage.py             # [5] T5 SHORT -> baca ./my-t5-model-short
├── templates/index.html          # UI: 1 kotak input + 2 kotak output (long & short)
├── my-t5-model/                  # T5 long fine-tuned (850 MB) - SUDAH ADA
├── my-t5-model-short/            # T5 short "best model" (850 MB) - SUDAH ADA
├── indobert_saliency_best_model/ # IndoBERT fine-tuned (497 MB)
├── requirements.txt
├── run_server.sh                 # watchdog auto-restart
├── setup_env.sh                  # buat ulang venv (kalau venv dihapus)
└── venv/                         # environment Python (1,3 GB, boleh dihapus)
```

## Menjalankan

```bash
cd ~/Desktop/deployment/deploy_local
./run_server.sh            # http://localhost:5001
```

Atau manual:
```bash
cd ~/Desktop/deployment/deploy_local
./venv/bin/python app.py   # PORT default 5001
```

Uji cepat:
```bash
curl -s http://localhost:5001/health | python -m json.tool
```

## Dua kotak output (long & short)

| Kotak UI | Stage | File model dibaca | Path default | Status sekarang |
|---|---|---|---|---|
| **Long Summary** | `t5_stage.py` | `T5_LONG_MODEL_PATH` | `./my-t5-model` | aktif |
| **Short Summary** | `t5_short_stage.py` | `T5_SHORT_MODEL_PATH` | `./my-t5-model-short` | **aktif** |

Kalau folder/bobot short hilang atau tidak lengkap:
- long summary tetap normal,
- kotak short menampilkan teks `[PLACEHOLDER]` + path yang harus diisi,
- `/health` mengembalikan `t5_short_status: "placeholder"`.

Status lain yang mungkin: `ok` (model termuat) dan `error` (folder ada tapi gagal dimuat).

> Input T5 **mengikuti `inputs_length` di `config.json` masing-masing**
> (long & short saat ini 1024). `selected_text` **langsung masuk T5** dan
> dipotong ke 1024 token pertama (`truncation=True`); tanpa chunking.
> Panjang output mengikuti `generation_config.json` (long `max_length: 500`,
> short `max_length: 200`). Info truncation ada di `/status`
> (`t5_truncated_tokens`, `method`).

## Mengganti / memperbarui checkpoint SHORT

Checkpoint short (`T5_Extractive_6Combination_MaxOuput200`) sudah dipasang
di `./my-t5-model-short` (status `ok`). Untuk menggantinya:

1. Siapkan checkpoint hasil training (format HuggingFace `T5ForConditionalGeneration`).
2. Taruh di folder `./my-t5-model-short/`. Isinya harus sama seperti `./my-t5-model`:

```
my-t5-model-short/
├── config.json               # wajib
├── generation_config.json    # disarankan: num_beams, max_length, dst.
├── model.safetensors         # wajib (atau pytorch_model.bin / *.index.json)
├── spiece.model              # wajib (tokenizer T5)
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

3. Kalau hasil training tidak menyertakan `config.json`/`tokenizer.json`/
   `special_tokens_map.json` (seperti checkpoint MaxOutput200 ini), salin
   file-file itu dari `./my-t5-model` — arsitektur dan vocab-nya sama.
4. Restart server (`./run_server.sh` sudah me-restart otomatis, atau Ctrl+C lalu ulang).
5. Cek: `curl -s http://localhost:5001/health` → `t5_short_loaded: true`, `t5_short_status: "ok"`.

Kalau checkpoint ada di luar folder project (mis. Drive), tidak perlu copy — cukup:

```bash
T5_SHORT_MODEL_PATH="/Volumes/Drive/t5-short" ./run_server.sh
```

> Panjang output short diatur oleh `generation_config.json` **di folder
> `my-t5-model-short`** (`max_length`, `num_beams`, `no_repeat_ngram_size`,
> dll). File ini bisa diganti tanpa menyentuh bobot model; setelah restart,
> nilai yang terpakai bisa dicek di `/health` (`t5_short_max_length`,
> `t5_short_num_beams`). Model long punya `generation_config.json` sendiri,
> jadi mengganti config short tidak memengaruhi long.

> Checkpoint short terpasang adalah hasil training
> `T5_Extractive_6Combination_MaxOuput200` (best global step 40,
> eval ROUGE-L 18.32). Bobotnya **berbeda** dari long
> (SHA-256 `c759dabf…119a91` vs `a5c99a50…820cb7`), dan decode-nya memakai
> `max_length: 200` (long: 500). Jadi output short memang berbeda dan
> lebih pendek daripada long.

## Konfigurasi (env, opsional)

| Variabel | Default | Keterangan |
|---|---|---|
| `PORT` | 5001 | port web |
| `INDOBERT_MODEL_PATH` | `./indobert_saliency_best_model` | checkpoint IndoBERT |
| `WHISPER_MODEL_SIZE` | `large-v3` | bisa `large-v3-turbo` (5x lebih cepat) |
| **`T5_LONG_MODEL_PATH`** | `./my-t5-model` | checkpoint T5 **long** (alias lama: `T5_MODEL_PATH`) |
| **`T5_SHORT_MODEL_PATH`** | `./my-t5-model-short` | checkpoint T5 **short** |

> Batas input dibaca dari `inputs_length` di `config.json`; output dari
> `generation_config.json`. Tidak ada chunking/hierarchy.
>
> Nilai yang terpasang sekarang:
>
> | Model | `inputs_length` | `max_length` output | `num_beams` |
> |---|---:|---:|---:|
> | long `./my-t5-model` | 1024 | 500 | 4 |
> | short `./my-t5-model-short` | 1024 | 200 | 4 |

Contoh lengkap:

```bash
T5_LONG_MODEL_PATH=./my-t5-model \
T5_SHORT_MODEL_PATH=./my-t5-model-short \
./run_server.sh
```

## Catatan memori

Dua model T5 dimuat bersamaan. Di Mac (MPS) total RAM/VRAM yang dipakai ± 2× ukuran
checkpoint. Kalau mesin berat, jalankan short di worker/container terpisah nanti —
`t5_short_stage.py` sudah berdiri sendiri dan hanya butuh `T5_SHORT_MODEL_PATH`.

## Menghemat ruang
`venv/` (1,3 GB) tidak wajib disimpan. Hapus lalu buat ulang kapan saja:

```bash
rm -rf venv && ./setup_env.sh
```
