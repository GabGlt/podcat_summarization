# -*- coding: utf-8 -*-
"""
preprocessing
=============================================================================
[2] PREPROCESSING (eksak EDA_Final.ipynb + IndoGPT label_document):
    a) clean_transcript  : buang kanji/hangul ASR, perbaiki stutter ASR,
                           buang filler, rapikan tanda baca & spasi
    b) segment_sentences : split kalimat; run-on >60 kata dipecah pada
                           kapital berikutnya; kalimat <4 kata dibuang
Usage:
    from preprocessing import clean_transcript, segment_sentences
    sents = segment_sentences(clean_transcript(text))
=============================================================================
"""

import re

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

_FILLERS = ['eh', 'anu', 'apa namanya', 'emm', 'hmm', 'oh',
            'gitu', 'gitu ya', 'kan ya']


def remove_stray_foreign_chars(text: str) -> str:
    """Bersihkan huruf kanji/hangul (error umum dari ASR)."""
    return re.sub(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', '', text)


def fix_asr_stutter(text: str) -> str:
    """Gabung kata diulang ASR: 'budi budi budi' -> 'budi'."""
    pattern = re.compile(r"\b(\w+)(?:[.,!]?\s+\1\b)+([.,!]?)", re.IGNORECASE)
    return pattern.sub(r"\1\2", text)


def remove_filler_words(text: str, fillers=None) -> str:
    if fillers is None:
        fillers = _FILLERS
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(f) for f in fillers) + r")\b[,.]?",
        re.IGNORECASE)
    return normalize_whitespace(pattern.sub("", text))


def normalize_punct_spacing(text: str) -> str:
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"([.,!?]){2,}", r"\1", text)
    text = re.sub(r"([.,!?])(?=[^\s])", r"\1 ", text)
    return text


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def unicode_normalize(text: str) -> str:
    """NFKC normalisasi + hapus karakter invisible & kontrol (dari zip
    Deployment: aman utk PDF/DOCX yg sering menampilkan karakter aneh)."""
    import unicodedata
    try:
        text = unicodedata.normalize("NFKC", text)
    except Exception:
        pass
    text = text.replace("\u200b", " ")   # zero-width space
    text = text.replace("\ufeff", " ")   # BOM
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return text


def clean_transcript(text: str, remove_fillers: bool = True) -> str:
    """Eksak flow EDA_Final.ipynb (+ unicode normalize dari zip):
    unicode -> stray chars -> fix stutter ASR -> buang filler -> rapikan tanda baca."""
    if not isinstance(text, str):
        return ""
    text = unicode_normalize(text)
    text = remove_stray_foreign_chars(text)
    text = fix_asr_stutter(text)
    if remove_fillers:
        text = remove_filler_words(text)
    text = normalize_punct_spacing(text)
    text = normalize_whitespace(text)
    return text


def segment_sentences(text: str, min_words: int = 4):
    """Eksak dari notebook IndoGPT (label_document):
    - split per kalimat
    - kalimat > 60 kata (run-on) dipecah pada huruf kapital berikutnya
    - kalimat < min_words (4) kata dibuang (umumnya respons singkat)
    """
    if not text:
        return []
    out = []
    for sent in _SENT_SPLIT.split(text):
        if len(sent.split()) > 60:
            subs = re.split(r"\s+(?=[A-Z][a-z])", sent)
        else:
            subs = [sent]
        for seg in subs:
            seg = seg.strip()
            if seg:
                out.append(seg)
    return [s for s in out if len(s.split()) >= min_words]


# nama lama dipertahankan agar app.py lama nyambung
segment_sentences_ipy = segment_sentences
