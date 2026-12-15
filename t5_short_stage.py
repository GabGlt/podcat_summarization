# -*- coding: utf-8 -*-
"""
t5_short_stage
=============================================================================
[5] T5 abstractive summarization - SHORT SUMMARY (single pass / truncate)

Model: fine-tuned T5 SHORT-summary checkpoint.
Lokasi default:

    ./my-t5-model-short/                     <- default (sudah terpasang)
    T5_SHORT_MODEL_PATH=/path/t5-short       <- override tanpa edit kode

File minimal di folder:
    config.json (wajib), model.safetensors / *.bin,
    generation_config.json (decode params), spiece.model, tokenizer.

TIDAK ADA chunking / hierarchical. selected_text langsung masuk T5;
tokenizer memotong ke `inputs_length` config (1024 token). Decode params
(max_length, num_beams, no_repeat_ngram) ikut generation_config.json.

Usage:
    from t5_short_stage import T5ShortSummarizer, check_model_dir
    ready, reason = check_model_dir("./my-t5-model-short")
    t5s = T5ShortSummarizer("./my-t5-model-short", device)
    short, info = t5s.summarize(selected_text, infer_lock=INFER_LOCK)
=============================================================================
"""

import logging
import os

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


DEFAULT_MAX_INPUT = 1024

WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


def check_model_dir(model_name: str):
    """Cek folder checkpoint short TANPA memuat model."""
    if not model_name:
        return False, "T5_SHORT_MODEL_PATH kosong."
    if not os.path.isdir(model_name):
        return False, (f"Folder model short belum ada: {model_name} "
                       f"(placeholder aktif).")
    if not os.path.isfile(os.path.join(model_name, "config.json")):
        return False, f"config.json tidak ditemukan di {model_name}."
    if not any(os.path.isfile(os.path.join(model_name, f))
               for f in WEIGHT_FILES):
        return False, (f"Bobot model tidak ditemukan di {model_name} "
                       f"(butuh salah satu: {', '.join(WEIGHT_FILES)}).")
    return True, ""


class T5ShortSummarizer:
    def __init__(self,
                 model_name: str = "./my-t5-model-short",
                 device: str = None,
                 max_input: int = None,
                 logger=None):
        self.model_name = model_name
        self.logger = logger or logging.getLogger("summarization-pipeline")

        ready, reason = check_model_dir(model_name)
        if not ready:
            raise RuntimeError(reason)

        if device is None:
            device = ("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available()
                      else "cpu")
        self.device = device

        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.to(self.device).eval()

        if max_input is None:
            max_input = (getattr(self.model.config, "inputs_length", None)
                         or getattr(self.model.config, "n_positions", None)
                         or DEFAULT_MAX_INPUT)
        self.max_input = int(max_input)

        gen = self.model.generation_config
        self.max_length = getattr(gen, "max_length", None)
        self.num_beams = getattr(gen, "num_beams", None)
        self.no_repeat_ngram_size = getattr(gen, "no_repeat_ngram_size", None)
        self.logger.info(
            f"[5] T5-short single-pass: max_input={self.max_input} token, "
            f"max_length={self.max_length} num_beams={self.num_beams}")
        if self.device == "cpu":
            torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

    @torch.no_grad()
    def _generate(self, text: str, infer_lock=None) -> str:
        if infer_lock is not None:
            with infer_lock:
                return self._generate_once(text)
        return self._generate_once(text)

    def _generate_once(self, text: str) -> str:
        enc = self.tok(text, return_tensors="pt", truncation=True,
                       max_length=self.max_input)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        try:
            out = self.model.generate(**enc)
        except Exception as exc:
            self.logger.warning(f"{self.device} generate error ({exc}); "
                                f"fallback CPU")
            self.model = self.model.to("cpu")
            self.device = "cpu"
            torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
            enc = self.tok(text, return_tensors="pt", truncation=True,
                           max_length=self.max_input)
            out = self.model.generate(**enc)
        return self.tok.decode(out[0], skip_special_tokens=True,
                               clean_up_tokenization_spaces=True)

    def summarize(self, selected_text: str, infer_lock=None):
        """[5] Satu pass; teks melebihi max_input dipotong di awal."""
        total_tokens = len(self.tok.encode(selected_text,
                                           add_special_tokens=False))
        final = self._generate(selected_text, infer_lock)
        used_tokens = min(total_tokens, max(0, self.max_input - 1))
        truncated_tokens = max(0, total_tokens - used_tokens)
        method = ("single-pass (truncated)" if truncated_tokens
                  else "single-pass")
        self.logger.info(
            f"[5] T5-short done: input={total_tokens} token, "
            f"kept={used_tokens}, truncated={truncated_tokens}, "
            f"method={method}")
        return final, {
            "t5_input_tokens": total_tokens,
            "t5_used_tokens": used_tokens,
            "t5_truncated_tokens": truncated_tokens,
            "t5_chunks": 1,
            "t5_max_input": self.max_input,
            "t5_max_length": self.max_length,
            "t5_num_beams": self.num_beams,
            "method": method,
        }
