"""app.
=============================================================================
 Long Document Text Summarization - Political (Indonesian)
=============================================================================
 Pipeline (5 stage, dipisah per file - siap deploy cloud/worker terpisah):
   [1] whisper_stage.py    : faster-whisper large-v3 (cuda fp16 / cpu int8)
   [2] preprocessing.py    : clean_transcript + segment_sentences
   [3] indobert_stage.py   : IndoBERT salient classifier (config checkpoint)
   [4] t5_stage.py         : T5 LONG summary  (model ./my-t5-model)
   [5] t5_short_stage.py   : T5 SHORT summary (model ./my-t5-model-short)

 Dua output (2 kotak di UI) dari input salient yang SAMA:
   selected_text -> [4] long summary  -> job["long_summary"]
                 -> [5] short summary -> job["short_summary"]
 Kedua model T5 memakai SINGLE PASS + TRUNCATE: selected_text langsung
 masuk T5 dan dipotong ke inputs_length config (1024 token). Tanpa chunking.
 Model short memakai checkpoint T5 MaxOutput300 di
 ./my-t5-model-short; kalau folder/bobot-nya tidak ada, kotak short
 menampilkan pesan placeholder dan long summary tetap jalan.

 Struktur app.py mengikuti Deployment.zip:
   CONFIGURATION -> LOAD MODELS -> JOB HELPERS -> PIPELINE (audio/text)
   -> ROUTES ("/", "/start", "/status", "/result", "/health")
   -> ERROR HANDLERS -> RUN

 Penguatan yang tetap dipertahankan dari hasil debugging Mac kita:
   - INFER_LOCK: inference model harus eksklusif (concurrent = segfault)
   - torch.mps.empty_cache() setiap job selesai (fragmentasi MPS)
   - device: cuda / mps / cpu + fallback bawaan tiap stage
=============================================================================
"""

import os
import time
import uuid
import logging
import tempfile
import threading

from concurrent.futures import ThreadPoolExecutor

import torch
from flask import Flask, render_template, request, jsonify

from whisper_stage import transcribe_audio
from preprocessing import clean_transcript, segment_sentences
from indobert_stage import SaliencyClassifier, select_salient_sentences
from t5_stage import T5Summarizer
from t5_short_stage import T5ShortSummarizer, check_model_dir


# =========================================================
# CONFIGURATION
# =========================================================

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("summarization-pipeline")

WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "large-v3")
INDOBERT_MODEL_PATH = os.getenv("INDOBERT_MODEL_PATH",
                                "./indobert_saliency_best_model")

# [4] LONG summary  -> t5_stage.py      (checkpoint sudah ada)
T5_LONG_MODEL_PATH = os.getenv("T5_LONG_MODEL_PATH",
                               os.getenv("T5_MODEL_PATH", "./my-t5-model"))
# [5] SHORT summary -> t5_short_stage.py (checkpoint best short, sudah ada)
T5_SHORT_MODEL_PATH = os.getenv("T5_SHORT_MODEL_PATH", "./my-t5-model-short")
# alias lama - biar kode/script eksternal yang pakai T5_MODEL_PATH tetap jalan
T5_MODEL_PATH = T5_LONG_MODEL_PATH

PORT = int(os.getenv("PORT", 5001))

DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm")

# Teks yang tampil di kotak Short Summary bila checkpoint belum lengkap.
SHORT_SUMMARY_PLACEHOLDER = (
    "[PLACEHOLDER] Model T5 short-summary tidak tersedia.\n\n"
    f"Folder: {T5_SHORT_MODEL_PATH}\n"
    "Isi: config.json, bobot, spiece.model, tokenizer, "
    "generation_config.json\n\n"
    "Setelah lengkap -> restart server, kotak ini aktif otomatis."
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True

# Worker terbatas (1) + INFER_LOCK: proses model tidak boleh bersamaan
# pada device yang sama - concurrent inference bisa segfault/konflik.
executor = ThreadPoolExecutor(max_workers=1)
INFER_LOCK = threading.Lock()

jobs = {}
jobs_lock = threading.Lock()


# =========================================================
# LOAD MODELS (sekali saat startup - tiap request tidak reload)
# =========================================================

long_summarizer = None      # [4] model long (dulu bernama `summarizer`)
short_summarizer = None     # [5] model short (None bila checkpoint tidak ada)
classifier = None
t5_load_error = None        # error model long
short_status = "placeholder"
short_note = ""             # alasan short belum aktif (ditampilkan di UI)

try:
    logger.info("[1] Loading Whisper large-v3 (faster-whisper) ...")
    from whisper_stage import load_whisper_model
    load_whisper_model()

    logger.info(f"[3] Loading IndoBERT salient classifier "
                f"'{INDOBERT_MODEL_PATH}' ({DEVICE}) ...")
    classifier = SaliencyClassifier(INDOBERT_MODEL_PATH, DEVICE)

    logger.info(f"[4] Loading T5 LONG '{T5_LONG_MODEL_PATH}' ({DEVICE}) ...")
    long_summarizer = T5Summarizer(T5_LONG_MODEL_PATH, DEVICE, logger=logger)
    logger.info("Model inti (whisper + indobert + t5-long) berhasil dimuat.")
except Exception:
    t5_load_error = "lihat server.log"
    logger.exception("Gagal memuat model inti.")

# [5] SHORT summary - dimuat TERPISAH supaya kegagalan/kosong tidak
# menggagalkan pipeline long. Selama folder belum ada -> placeholder.
short_ready, short_reason = check_model_dir(T5_SHORT_MODEL_PATH)
if short_ready:
    try:
        logger.info(f"[5] Loading T5 SHORT '{T5_SHORT_MODEL_PATH}' "
                    f"({DEVICE}) ...")
        short_summarizer = T5ShortSummarizer(T5_SHORT_MODEL_PATH, DEVICE,
                                             logger=logger)
        short_status = "ok"
        short_note = ""
        logger.info("Model short berhasil dimuat.")
    except Exception as exc:
        short_status = "error"
        short_note = f"Gagal memuat model short: {exc}"
        logger.exception("Gagal memuat model short.")
else:
    short_status = "placeholder"
    short_note = short_reason
    logger.warning("[5] T5 SHORT belum aktif -> %s", short_reason)


# =========================================================
# JOB HELPERS
# =========================================================

def update_job(job_id, **values):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(values)


def get_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        return dict(job) if job else None


def create_job(kind):
    job_id = uuid.uuid4().hex
    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "message": "Menunggu proses...",
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "text": "",
            # `summary` = alias long_summary (kompatibilitas frontend lama)
            "summary": "",
            "long_summary": "",
            "short_summary": "",
            "short_status": short_status,
            "short_note": short_note,
            "salient": 0,
            "candidates": 0,
            "t5_input_tokens": 0,
            "t5_used_tokens": 0,
            "t5_truncated_tokens": 0,
            "t5_max_input": None,
            "t5_max_length": None,
            "t5_num_beams": None,
            "t5_hierarchy_trigger": None,
            "t5_input_tokens_short": 0,
            "t5_used_tokens_short": 0,
            "t5_truncated_tokens_short": 0,
            "t5_max_input_short": None,
            "t5_max_length_short": None,
            "t5_num_beams_short": None,
            "t5_hierarchy_trigger_short": None,
            "elapsed_seconds": 0,
            "compression_ratio": 0,
            "error": None,
        }
    return job_id


# =========================================================
# SUMMARIZATION PIPELINE ([2] -> [3] -> [4] long -> [5] short)
# =========================================================

def generate_short_summary(selected_text):
    """[5] Ringkasan pendek.

    Return: (summary, info, status, note)
      status "ok"          -> model short asli
      status "placeholder" -> belum ada model, teks placeholder
      status "error"       -> model ada tapi gagal generate
    """
    if short_summarizer is None:
        return (SHORT_SUMMARY_PLACEHOLDER, {}, short_status, short_note)
    try:
        summary, info = short_summarizer.summarize(selected_text,
                                                   infer_lock=INFER_LOCK)
        if not summary or not summary.strip():
            raise ValueError("T5 short menghasilkan ringkasan kosong.")
        return summary, info, "ok", ""
    except Exception as exc:
        logger.exception("T5 short gagal, memakai placeholder.")
        return (SHORT_SUMMARY_PLACEHOLDER, {}, "error", str(exc))


def process_transcript(job_id, transcript, start_time):
    try:
        update_job(job_id, status="processing",
                   message="Preprocessing transcript...")

        if not transcript or not transcript.strip():
            raise ValueError("Transkrip kosong.")

        # [2] Preprocessing
        cleaned_text = clean_transcript(transcript)
        sentences = segment_sentences(cleaned_text)
        if not cleaned_text or not sentences:
            raise ValueError("Teks kosong setelah preprocessing.")

        # [3] IndoBERT: pilih kalimat salient
        update_job(job_id, message="Selecting salient sentences (IndoBERT)...")
        if classifier is None:
            raise RuntimeError(
                "Model IndoBERT gagal dimuat. "
                f"Path: {INDOBERT_MODEL_PATH}. Detail: {t5_load_error}")
        selected_sentences, info = select_salient_sentences(
            classifier, sentences, infer_lock=INFER_LOCK)
        selected_text = " ".join(selected_sentences).strip()
        if not selected_text:
            raise ValueError(
                "IndoBERT tidak memilih kalimat. "
                "Periksa checkpoint dan pemetaan label.")

        # [4] T5 LONG: single pass, truncate ke inputs_length
        update_job(job_id, message="Generating long summary (T5-long)...")
        if long_summarizer is None:
            raise RuntimeError(
                f"Model T5 long gagal dimuat. Path: {T5_LONG_MODEL_PATH}. "
                f"Detail: {t5_load_error}")
        t_long = time.time()
        long_summary, info_long = long_summarizer.summarize(
            selected_text, infer_lock=INFER_LOCK)
        long_seconds = round(time.time() - t_long, 2)
        if not long_summary or not long_summary.strip():
            raise ValueError("T5 long menghasilkan ringkasan kosong.")

        # [5] T5 SHORT: generate short summary (placeholder bila model
        # belum dipasang; kegagalan short TIDAK menggagalkan job)
        update_job(job_id, message="Generating short summary (T5-short)...")
        t_short = time.time()
        short_summary, info_short, short_job_status, short_job_note = \
            generate_short_summary(selected_text)
        short_seconds = round(time.time() - t_short, 2)

        # Compression dihitung dari jumlah karakter (per output box).
        input_chars = max(len(cleaned_text), 1)
        compression_ratio = round(len(long_summary) / input_chars, 3)
        compression_ratio_short = (
            round(len(short_summary) / input_chars, 3)
            if short_job_status == "ok" else 0)
        elapsed = round(time.time() - start_time, 2)

        update_job(
            job_id,
            status="done",
            message="Summary completed.",
            summary=long_summary,               # alias lama
            long_summary=long_summary,
            short_summary=short_summary,
            short_status=short_job_status,
            short_note=short_job_note,
            text=transcript,
            original_transcript=transcript,
            cleaned_transcript=cleaned_text,
            selected_text=selected_text,
            salient=len(selected_sentences),
            candidates=info.get("candidates", len(sentences)),
            non_salient=info.get("non_salient", 0),
            avg_salient_prob=info.get("avg_salient_prob"),
            t5_chunks=info_long.get("t5_chunks"),
            method=info_long.get("method"),
            t5_input_tokens=info_long.get("t5_input_tokens"),
            t5_used_tokens=info_long.get("t5_used_tokens"),
            t5_truncated_tokens=info_long.get("t5_truncated_tokens"),
            t5_max_input=info_long.get("t5_max_input"),
            t5_max_length=info_long.get("t5_max_length"),
            t5_num_beams=info_long.get("t5_num_beams"),
            t5_hierarchy_trigger=info_long.get("t5_hierarchy_trigger"),
            t5_chunks_short=info_short.get("t5_chunks"),
            method_short=info_short.get("method"),
            t5_input_tokens_short=info_short.get("t5_input_tokens"),
            t5_used_tokens_short=info_short.get("t5_used_tokens"),
            t5_truncated_tokens_short=info_short.get("t5_truncated_tokens"),
            t5_max_input_short=info_short.get("t5_max_input"),
            t5_max_length_short=info_short.get("t5_max_length"),
            t5_num_beams_short=info_short.get("t5_num_beams"),
            t5_hierarchy_trigger_short=info_short.get("t5_hierarchy_trigger"),
            long_seconds=long_seconds,
            short_seconds=short_seconds,
            elapsed_seconds=elapsed,
            compression_ratio=compression_ratio,
            compression_ratio_short=compression_ratio_short,
        )
        logger.info("Job %s selesai dalam %s detik.", job_id, elapsed)

    except Exception as exc:
        logger.exception("Job %s gagal.", job_id)
        update_job(job_id, status="error", message=str(exc), error=str(exc))


# =========================================================
# AUDIO PIPELINE ([1] Whisper lalu lanjut summarization)
# =========================================================

def process_audio(job_id, audio_bytes, filename):
    temp_path = None
    start_time = time.time()

    try:
        suffix = os.path.splitext(filename)[1].lower()
        if suffix not in AUDIO_EXTS:
            raise ValueError("Unsupported audio format.")

        os.makedirs("cache", exist_ok=True)
        temp_path = os.path.join("cache", f"audio_{job_id[:8]}{suffix}")
        with open(temp_path, "wb") as temp_file:
            temp_file.write(audio_bytes)

        update_job(job_id, status="transcribing",
                   message="Transcribing audio with Whisper...")

        with INFER_LOCK:
            transcript = transcribe_audio(temp_path,
                                          model_size=WHISPER_MODEL_SIZE)

        if not transcript or not transcript.strip():
            raise ValueError("Whisper tidak menghasilkan transkrip.")

        # HTML mengambil transkrip melalui /result/<job_id>.
        update_job(job_id, status="transcribed",
                   message="Transcription completed.",
                   text=transcript,
                   original_transcript=transcript)

        # Lanjutkan pipeline summarization pada job yang sama.
        process_transcript(job_id, transcript, start_time)

    except Exception as exc:
        logger.exception("Audio job %s gagal.", job_id)
        update_job(job_id, status="error", message=str(exc), error=str(exc))

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                logger.warning("Gagal menghapus file sementara: %s",
                               temp_path)
        # Lepas memori cached MPS (fragmentasi) agar GPU tetap kencang
        # saat dipakai berulang - bobot model tetap termuat.
        try:
            if DEVICE == "mps":
                torch.mps.empty_cache()
        except Exception:
            pass


# =========================================================
# MAIN PAGE
# =========================================================

@app.route("/", methods=["GET"])
def index():
    device_label = DEVICE.upper() if DEVICE != "cpu" else "CPU"
    return render_template("index.html",
                           device=device_label,
                           model=T5_LONG_MODEL_PATH,      # alias lama
                           model_long=T5_LONG_MODEL_PATH,
                           model_short=T5_SHORT_MODEL_PATH,
                           short_ready=short_summarizer is not None,
                           short_status=short_status,
                           short_note=short_note)


# =========================================================
# START JOB: TEXT OR AUDIO
# =========================================================

@app.route("/start", methods=["POST"])
def start():
    try:
        kind = (request.form.get("kind")
                or request.args.get("kind", "")).lower()

        if request.is_json:
            payload = request.get_json(silent=True) or {}
            text_input = str(payload.get("text", "")).strip()
        else:
            text_input = request.form.get(
                "text", request.form.get("transcript", "")).strip()

        audio_file = request.files.get("file")

        # TEXT JOB
        if kind == "text" or (not kind and text_input):
            if not text_input:
                return jsonify({
                    "status": "error",
                    "message": "Masukkan teks terlebih dahulu."}), 400
            if len(text_input.split()) < 30:
                return jsonify({
                    "status": "error",
                    "message": "Text too short (min ~30 words)."}), 400

            job_id = create_job("text")
            executor.submit(process_transcript,
                            job_id, text_input, time.time())
            return jsonify({
                "status": "queued",
                "job_id": job_id,
                "message": "Text summarization queued."}), 202

        # AUDIO JOB
        if audio_file and audio_file.filename:
            filename = os.path.basename(audio_file.filename)
            audio_bytes = audio_file.read()
            if not audio_bytes:
                return jsonify({
                    "status": "error",
                    "message": "File audio kosong."}), 400

            job_id = create_job("transcribe")
            executor.submit(process_audio,
                            job_id, audio_bytes, filename)
            return jsonify({
                "status": "queued",
                "job_id": job_id,
                "message": "Audio processing queued."}), 202

        return jsonify({
            "status": "error",
            "message": "Kirim teks atau unggah file audio."}), 400

    except Exception as exc:
        logger.exception("Gagal memulai job.")
        return jsonify({"status": "error", "message": str(exc)}), 500


# =========================================================
# JOB STATUS (polling ringan - tanpa transcript penuh)
# =========================================================

@app.route("/status/<job_id>", methods=["GET"])
def status(job_id):
    job = get_job(job_id)
    if job is None:
        return jsonify({
            "status": "error",
            "message": "Job tidak ditemukan."}), 404
    if job.get("status") == "transcribed":
        # tampilkan panjang transkrip saja, isi lewat /result
        job["transcript_length"] = len(job.get("text", ""))
        job.pop("text", None)
    text_now = job.get("text", "") or job.get("original_transcript", "")
    return jsonify({
        "job_id": job_id,
        "status": job.get("status"),
        "message": job.get("message", ""),
        # dua output box
        "summary": job.get("long_summary", job.get("summary", "")),
        "long_summary": job.get("long_summary", ""),
        "short_summary": job.get("short_summary", ""),
        "short_status": job.get("short_status", short_status),
        "short_note": job.get("short_note", ""),
        "long_seconds": job.get("long_seconds", 0),
        "short_seconds": job.get("short_seconds", 0),
        "salient": job.get("salient", 0),
        "candidates": job.get("candidates", 0),
        "t5_input_tokens": job.get("t5_input_tokens", 0),
        "t5_used_tokens": job.get("t5_used_tokens", 0),
        "t5_truncated_tokens": job.get("t5_truncated_tokens", 0),
        "t5_max_input": job.get("t5_max_input"),
        "t5_max_length": job.get("t5_max_length"),
        "t5_num_beams": job.get("t5_num_beams"),
        "t5_hierarchy_trigger": job.get("t5_hierarchy_trigger"),
        "t5_input_tokens_short": job.get("t5_input_tokens_short", 0),
        "t5_used_tokens_short": job.get("t5_used_tokens_short", 0),
        "t5_truncated_tokens_short": job.get("t5_truncated_tokens_short", 0),
        "t5_max_input_short": job.get("t5_max_input_short"),
        "t5_max_length_short": job.get("t5_max_length_short"),
        "t5_num_beams_short": job.get("t5_num_beams_short"),
        "t5_hierarchy_trigger_short": job.get("t5_hierarchy_trigger_short"),
        "method": job.get("method"),
        "method_short": job.get("method_short"),
        "elapsed_seconds": job.get("elapsed_seconds", 0),
        "compression_ratio": job.get("compression_ratio", 0),
        "compression_ratio_short": job.get("compression_ratio_short", 0),
        "transcript_length": job.get("transcript_length", 0),
        # jumlah kata INPUT (untuk hitung compression % di frontend)
        "input_words": len((text_now or "").split()) if text_now else 0,
    })


# =========================================================
# TRANSCRIPT RESULT (full payload job)
# =========================================================

@app.route("/result/<job_id>", methods=["GET"])
def result(job_id):
    job = get_job(job_id)
    if job is None:
        return jsonify({
            "status": "error",
            "message": "Job tidak ditemukan."}), 404
    return jsonify(job)


# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/health", methods=["GET"])
def health():
    asr_device = ("cuda fp16" if torch.cuda.is_available()
                  else "cpu int8")
    return jsonify({
        "status": "healthy",
        "t5_loaded": long_summarizer is not None,          # alias lama
        "t5_model_path": T5_LONG_MODEL_PATH,               # alias lama
        "t5_long_loaded": long_summarizer is not None,
        "t5_long_model_path": T5_LONG_MODEL_PATH,
        "t5_max_input": getattr(long_summarizer, "max_input", None),
        "t5_max_length": getattr(long_summarizer, "max_length", None),
        "t5_num_beams": getattr(long_summarizer, "num_beams", None),
        "t5_no_repeat_ngram_size": getattr(
            long_summarizer, "no_repeat_ngram_size", None),
        "t5_input_mode": ("single-pass truncate (max "
                          f"{getattr(long_summarizer, 'max_input', '?')} token)"),
        "t5_short_loaded": short_summarizer is not None,
        "t5_short_model_path": T5_SHORT_MODEL_PATH,
        "t5_short_max_input": getattr(short_summarizer, "max_input", None),
        "t5_short_max_length": getattr(short_summarizer, "max_length", None),
        "t5_short_num_beams": getattr(short_summarizer, "num_beams", None),
        "t5_short_no_repeat_ngram_size": getattr(
            short_summarizer, "no_repeat_ngram_size", None),
        "t5_short_status": short_status,
        "t5_short_note": short_note,
        "t5_load_error": t5_load_error,
        "indobert_loaded": classifier is not None,
        "indobert_model_path": INDOBERT_MODEL_PATH,
        "stage1_transcript": f"faster-whisper large-v3 {asr_device}",
        "stage2_preprocessing": ("clean_transcript (EDA_Final) + "
                                 "segment_sentences (>60 kata pecah, "
                                 "<4 kata buang)"),
        "device": DEVICE,
    })


# =========================================================
# ERROR HANDLERS
# =========================================================

@app.errorhandler(404)
def not_found(_error):
    return jsonify({
        "status": "error",
        "message": "Endpoint tidak ditemukan."}), 404


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "status": "error",
        "message": "Ukuran file terlalu besar."}), 413


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
