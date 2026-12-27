import os
import subprocess

from groq import Groq

_MODEL_CACHE = {}


def load_whisper_model(model_size="whisper-large-v3"):
    if "client" not in _MODEL_CACHE:
        _MODEL_CACHE["client"] = Groq(api_key=os.getenv("GROQ_API_KEY"))

    return _MODEL_CACHE["client"]


def compress_audio(audio_path):
    out_path = os.path.splitext(audio_path)[0] + "_16k.ogg"

    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", audio_path,
         "-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", "24k",
         out_path],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg gagal: {result.stderr.strip()}")

    return out_path


def transcribe_audio(
    audio_path,
    model_size="whisper-large-v3",
    language="id",
):
    client = load_whisper_model(model_size)
    compressed_path = compress_audio(audio_path)

    try:
        with open(compressed_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(os.path.basename(compressed_path), audio_file.read()),
                model=model_size,
                language=language,
                temperature=0.0,
            )
    finally:
        if os.path.exists(compressed_path):
            os.remove(compressed_path)

    return (transcription.text or "").strip()