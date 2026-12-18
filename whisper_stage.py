import torch
from faster_whisper import WhisperModel

_MODEL_CACHE = {}

def load_whisper_model(model_size="large-v3"):
    if model_size not in _MODEL_CACHE:
        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16"
        else:
            device = "cpu"
            compute_type = "int8"

        model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )

        _MODEL_CACHE[model_size] = model

    return _MODEL_CACHE[model_size]


def transcribe_audio(
    audio_path,
    model_size="large-v3",
    language="id",
):
    model = load_whisper_model(model_size)

    segments, info = model.transcribe(
        audio_path,
        language=language,
        task="transcribe",
        condition_on_previous_text=False,
        vad_filter=True,
    )

    transcript_parts = []

    for segment in segments:
        segment_text = (segment.text or "").strip()

        if segment_text:
            transcript_parts.append(segment_text)

    return " ".join(transcript_parts).strip()
