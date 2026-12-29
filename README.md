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

---

## Catatan

- **Batas upload:** 100 MB. Audio dikompres ke Opus 24 kbps (± 11 MB per jam) supaya di bawah batas Groq 25 MB.
- **Antrean:** job diproses satu per satu.
- **T5:** input dipotong di 1024 token (tanpa chunking). Output maksimal 500 token (long) dan 200 token (short).
