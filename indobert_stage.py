# -*- coding: utf-8 -*-
"""
indobert_stage
=============================================================================
[3] SALIENT / NON-SALIENT - IndoBERT fine-tuned classifier
  Model: fine-tuned checkpoint ./indobert_saliency_best_model
    - BertForSequenceClassification, id2label: 0=non-salient, 1=salient
    - sesuai notebook IndoBERT_Saliency_Classifier_StepByStep:
      prediksi argmax(logits) @ MAX_LENGTH=512
  Rule balancing (aturan label_document ipynb): bila SEMUA kalimat
  disebut salient (dokumen >= 6 kalimat) → hanya sepaluh teratas
  (probability tertinggi) yang diselamatkan.
Usage:
    from indobert_stage import SaliencyClassifier
    clf = SaliencyClassifier('./indobert_saliency_best_model', device)
    salient, info = select_salient_sentences(clf, sents)
      (select_salient_sentences menerima INFER_LOCK dari pemilik server)
=============================================================================
"""

import os

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DEFAULT_CHECKPOINT = os.getenv(
    "INDOBERT_CLASSIFIER_DIR", "./indobert_saliency_best_model")


class SaliencyClassifier:
    def __init__(self, path: str, device: str):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.to(device).eval()
        self.device = device
        self.id2label = self.model.config.id2label  # {0:'non-salient',1:'salient'}
        # max_length ikut checkpoint (pola zip Deployment) - sumbernya config
        # model (max_position_embeddings=512), BUKAN tokenizer_config karena
        # model_max_length hasil Trainer save berisi nilai sampah (1e309).
        self.max_length = int(getattr(self.model.config,
                                      "max_position_embeddings", 512))

    @torch.no_grad()
    def predict(self, sentences):
        """Label per kalimat: {label:'salient'|'nonsalient', prob: float}.

        Prediksi sesuai notebook: argmax(logits) pada MAX_LENGTH=512.
        """
        results = []
        for s in sentences:
            enc = self.tok(s, return_tensors="pt", truncation=True,
                           max_length=self.max_length)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1)
            pred = int(torch.argmax(logits).item())
            results.append({
                "label": self.id2label[pred].replace("-", ""),
                "prob": float(probs[pred].item()),
            })
        return results


def select_salient_sentences(classifier, sents, infer_lock=None):
    """Pilih kalimat salient + aturan balancing-half notebook.

    Return: (salient, info_dict)
    """
    import logging
    logger = logging.getLogger("summarization-pipeline")

    if infer_lock is not None:
        with infer_lock:
            preds = classifier.predict(sents)
    else:
        preds = classifier.predict(sents)

    salient = [s for s, p in zip(sents, preds) if p["label"] == "salient"]
    balanced = False
    m = len(sents)
    if len(salient) == m and m >= 6:
        order = sorted(zip(sents, preds), key=lambda sp: sp[1]["prob"],
                       reverse=True)
        keep = {s for s, _ in order[: max(1, m // 2)]}
        salient = [s for s in sents if s in keep]
        balanced = True

    info = {"total_sentences": len(sents),
            "candidates": len(sents),
            "salient": len(salient),
            "non_salient": len(sents) - len(salient),
            "balanced_half": balanced,
            "avg_salient_prob": round(
                sum(p["prob"] for p, s in zip(preds, sents)
                    if p["label"] == "salient")
                / max(len(salient), 1), 3)}
    logger.info(f"[3] SALIENCY: {info['salient']} salient, "
                f"{info['non_salient']} non-salient "
                f"(avg prob {info['avg_salient_prob']}"
                f"{', balanced-half rule ipynb' if balanced else ''})")
    return salient, info
