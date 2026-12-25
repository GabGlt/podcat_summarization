import re
import unicodedata

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_FILLERS = [
    'eh', 'anu', 'apa namanya', 'emm', 'hmm', 'oh', 'gitu', 'gitu ya', 'kan ya',
    'ah', 'ya', 'kan', 'nih', 'tuh', 'sih', 'lah', 'loh', 'lho',
    'kok', 'dong', 'deh', 'em', 'ee', 'eee', 'ehm', 'eem',
]

NONSTANDARD_RE = re.compile(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\ufffd]')
KONTROL_RE = re.compile(r'[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]')
TOKEN_RE = re.compile(r"\w+", re.UNICODE)

BENTUK_BAKU_ENTITAS = [
    "NasDem", "PDIP", "Gerindra", "Golkar", "PKB", "PKS", "Demokrat", "PAN",
    "Jokowi", "Prabowo", "Anies", "Megawati", "Puan", "Gibran", "Kaesang",
    "Sjafrie", "Airlangga", "Dasco", "Bobby", "Dedi", "Cak Imin",
    "Koperasi", "Desa", "Merah", "Putih", "Tempo", "Indonesia",
    "Kemenkop", "Kemenhan", "Kementerian", "Badan", "Keahlian",
    "DPR", "MK", "KPK", "BUMN", "BGN", "KDMP", "KOPDES", "PSI",
]
_baku = {b.lower(): b for b in BENTUK_BAKU_ENTITAS}

def unify_case(text):
    return TOKEN_RE.sub(lambda m: _baku.get(m.group(0).lower(), m.group(0)), str(text))

def unicode_normalize(text: str) -> str:
    try:
        text = unicodedata.normalize("NFKC", text)
    except Exception:
        pass
    return text.replace("\u200b", " ").replace("\ufeff", " ")


def remove_nonstandard_chars(text: str) -> str:
    return KONTROL_RE.sub("", NONSTANDARD_RE.sub("", text))

def remove_stray_foreign_chars(text: str) -> str:
    return remove_nonstandard_chars(text)

def fix_asr_stutter(text: str) -> str:
    pattern = re.compile(
        r"\b(\w+)(?:[.,!?]?\s+\1\b)+([.,!?]?)", re.IGNORECASE)
    return pattern.sub(r"\1\2", text)

def normalize_punct_spacing(text: str) -> str:
    text = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", text)
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"([.,!?])\1+", r"\1", text)
    text = re.sub(r",([.!?])", r"\1", text)          
    text = re.sub(r"(?<=[a-z])([.,!?])(?=[A-Z][a-z])", r"\1 ", text)
    return text

def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def remove_filler_words(text: str, fillers=None) -> str:
    fillers = list(fillers or _FILLERS)
    fillers.sort(key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(f) for f in fillers) + r")\b,?",
        re.IGNORECASE)
    return normalize_whitespace(pattern.sub("", text))

def clean_transcript(text: str, remove_fillers: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = remove_nonstandard_chars(text)
    text = fix_asr_stutter(text)
    if remove_fillers:
        text = remove_filler_words(text)
    text = normalize_punct_spacing(text)
    text = normalize_whitespace(text)
    return fix_sentence_case(text)

def clean_transcript_multi(text: str, remove_fillers: bool = True,
                           max_passes: int = 5) -> str:
    """Ulangi tahap 3–7 sampai stabil, seperti notebook."""
    if not isinstance(text, str):
        return ""
    for _ in range(max_passes):
        nxt = clean_transcript(text, remove_fillers=remove_fillers)
        if nxt == text:
            return nxt
        text = nxt
    return text


def hapus_blok_berulang(teks: str, min_kata: int = 30,
                        jendela: int = 30):
    """Hapus blok panjang yang terulang persis (cell 42 notebook).

    Return ``(teks_bersih, daftar_blok_dihapus)``.
    """
    w = str(teks).split()
    idx, potong = {}, []
    i = 0
    while i <= len(w) - jendela:
        kunci = tuple(w[i:i + jendela])
        if kunci in idx:
            j = idx[kunci]
            akhir = jendela
            while i + akhir < len(w) and w[j + akhir] == w[i + akhir]:
                akhir += 1
            if akhir >= min_kata and j < i - akhir:
                potong.append((j, i, akhir))
                i += akhir
                continue
        else:
            idx[kunci] = i
        i += 1
    for _j, posisi, akhir in reversed(potong):
        del w[posisi:posisi + akhir]
    return normalize_whitespace(" ".join(w)), potong

def split_sents(text: str):
    return [s.strip() for s in _SENT_SPLIT.split(str(text)) if s.strip()]


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", str(text)))

KATA_FUNGSI = set("""
dan atau di ke dari yang ini itu juga hanya terus bisa kalian kamu kita saya gue gua aku anda
teman-teman guys oke ya kan nah jadi untuk pada dengan saja aja tuh sih deh dong lah mantap
terima kasih yuk yaudah nya the a an oleh sebagai kepada kami ayo mari silakan wajib klik link co
jangan beberapa para semua setiap plus bye dadah sampai jumpa ketemu mendukung jurnalisme
berkualitas berlangganan langganan tempo majalah podcast channel konten hak cipta bajakan subscribe
subcribe halo hai selamat datang kembali jumpa lagi menonton mendengarkan berkembang tumbuh pemirsa
penonton pendengar teman harus ingin pengen minta tolong mohon maaf karena ada
remon nusrikang dusrikang desirikang remondo francisca kristi krista kristasana kisirosana rosana
pranciska pranciska christy egy egya adiatama atama daniel ahmad fajri aman fadzi husein hussein
abri dongoran abridongoran amri erwan fajar pep ricky ferdianto youtube spotify instagram twitter
facebook ecommerce deskripsi iklan sponsor
""".split())

# ------------------------------------------------------------
# (a) KAMUS FRASA BOILERPLATE — hardcode, bukan regex pola
# ------------------------------------------------------------
FRASA_SALAM = [
    "assalamualaikum",
    "assalamualaikum warahmatullahi wabarakatuh",
    "wassalamualaikum",
    "waalaikumsalam",
    "warahmatullahi wabarakatuh",
    "wr wb",
    "wr",
    "wb",
    "bismillahirrahmanirrahim",
    "alhamdulillah",
    "hahaha",
]

FRASA_INTRO_OUTRO = [
    "jumpa lagi di bocor alus politik",
    "halo semua",
    "terima kasih sudah menonton",
    "terima kasih telah menonton",
    "sampai jumpa",
    "sampai ketemu lagi",
    "terima kasih",
    "terimakasih",
    "bye-bye",
    "dadah",
    "produced by totalpolitik",
    "salam sctv",
]

FRASA_PROMO = [
    "saksikan terus bocor alus politik",
    "bocor alus politik",
    "di youtube tempo",
    "youtubetempo.co",
    "mendengarkannya di spotify",
    "spotify",
    "majalah tempo",
    "tempo plus",
    "berlangganan",
    "subscribe",
    "link di deskripsi",
    "klik di link",
    "baca laporan",
    "konten bajakan",
    "hak cipta",
    "dukung terus jurnalisme",
    "jurnalisme berkualitas",
]

def _token_frasa(teks):
    return tuple(re.findall(r'[\w-]+', str(teks).lower()))

_FRASA_GRUP = {}
for _grup, _daftar in [('salam', FRASA_SALAM), ('intro_outro', FRASA_INTRO_OUTRO),
                       ('promo', FRASA_PROMO)]:
    for _frasa in _daftar:
        _tok = _token_frasa(_frasa)
        if _tok:
            _FRASA_GRUP[_tok] = (_grup, _frasa)
_URUT_FRASA = sorted(_FRASA_GRUP, key=lambda t: (-len(t), -len(' '.join(t))))
_FRASA_AWAL = {}
for _f in _URUT_FRASA:
    _FRASA_AWAL.setdefault(_f[0], []).append(_f)

def cari_frasa_boilerplate(text):
    """Cari frasa boilerplate hardcoded; cocok per token kata utuh."""
    toks = [(m.group(0).lower(), m.start(), m.end())
            for m in re.finditer(r'[\w-]+', str(text))]
    kandidat = []
    for i in range(len(toks)):
        for f in _FRASA_AWAL.get(toks[i][0], []):
            n = len(f)
            if i + n <= len(toks) and all(toks[i + k][0] == f[k] for k in range(n)):
                grup, frasa = _FRASA_GRUP[f]
                kandidat.append({'ti': i, 'tj': i + n,
                                 'start': toks[i][1], 'end': toks[i + n - 1][2],
                                 'grup': grup, 'frasa': frasa})
    # longest-first lalu pilih yang tidak tumpang tindih
    kandidat.sort(key=lambda m: (-(m['tj'] - m['ti']), m['ti']))
    terpilih, terpakai = [], set()
    for m in kandidat:
        rentang = set(range(m['ti'], m['tj']))
        if rentang & terpakai:
            continue
        terpakai |= rentang
        terpilih.append(m)
    terpilih.sort(key=lambda m: m['start'])
    return terpilih

def ada_frasa_boilerplate(text):
    """True bila kalimat memuat salah satu frasa boilerplate hardcoded."""
    return bool(cari_frasa_boilerplate(text))


def kata_isi(text):
    return [w for w in re.findall(r"\w+", str(text).lower())
            if w not in KATA_FUNGSI]


def rapikan_spasi(text, akhir=""):
    text = re.sub(r"\s+", " ", str(text))
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"([.,!?])(?:\s*[.,!?])+", r"\1", text)
    text = re.sub(r"[\s,;:-]+$", "", text)
    text = re.sub(r"^[\s,;:-]+", "", text)
    return (text + akhir).strip() if text else ""

def _buang_semua_frasa(text, cocok):
    """Bantu hitung sisa isi: buang semua span frasa yang cocok (di memori)."""
    hasil = str(text)
    for m in sorted(cocok, key=lambda x: x['start'], reverse=True):
        hasil = hasil[:m['start']] + ' ' + hasil[m['end']:]
    return rapikan_spasi(hasil)

def _mundur_batas_kiri(text, pos):
    """Mundurkan titik potong melewati spasi + kata fungsi (hindari sisa 'di Spotify')."""
    while True:
        sebelum = text[:pos]
        m = re.search(r'(\w+)[\s,;:-]*$', sebelum)
        if not m:
            break
        if m.group(1).lower() in KATA_FUNGSI:
            pos = m.start()
        else:
            break
    return pos

def is_boilerplate_sentence(kalimat, posisi, total_kalimat, ambang=10, ambang_tepi=16):
    """True hanya bila kalimat *hampir seluruhnya* boilerplate.

    Aturan aman:
    - kalimat > 60 kata tidak pernah dihapus utuh (nanti dipecah dulu di remove_boilerplate);
    - kalimat yang masih menyimpan kata isi tidak dihapus utuh; cukup dipotong frasanya di tepi
      oleh strip_boilerplate_spans().
    """
    cocok = cari_frasa_boilerplate(kalimat)
    if not cocok:
        return False
    toks = re.findall(r'\w+', str(kalimat))
    n_tok = len(toks)
    if n_tok > 60:
        return False
    sisa = _buang_semua_frasa(kalimat, cocok)
    n_isi = len(kata_isi(sisa))
    n_match = sum(m['tj'] - m['ti'] for m in cocok)
    coverage = n_match / max(1, n_tok)
    if n_isi == 0:
        return True
    if n_isi <= 2 and coverage >= 0.4:
        return True
    if n_tok <= 10 and n_isi <= 3:
        return True
    return False


def strip_boilerplate_spans(kalimat):
    """Potong frasa boilerplate yang menempel di kalimat isi tanpa overcleaning.

    Aturan ketat:
    - salam: interjeksi murni, boleh dibuang walau di tengah kalimat;
    - intro/outro: hanya dipotong bila menempel persis di AWAL/AKHIR kalimat;
    - promo: TIDAK dipotong di kalimat campuran (hanya dibuang lewat
      is_boilerplate_sentence bila kalimatnya memang hampir seluruhnya promo).
    """
    hasil = str(kalimat)
    berubah = True
    while berubah and hasil:
        berubah = False
        cocok = cari_frasa_boilerplate(hasil)
        if not cocok:
            break
        kuat = [m for m in cocok if m['grup'] == 'salam']
        if kuat:
            m = kuat[-1]
            hasil = rapikan_spasi(hasil[:m['start']] + ' ' + hasil[m['end']:])
            berubah = True
            continue

        n_tok = len(re.findall(r'[\w-]+', hasil))
        terakhir = cocok[-1]
        if terakhir['grup'] == 'intro_outro' and terakhir['tj'] == n_tok:
            potong = _mundur_batas_kiri(hasil, terakhir['start'])
            hasil = rapikan_spasi(hasil[:potong])
            berubah = True
            continue

        pertama = cocok[0]
        if pertama['grup'] == 'intro_outro' and pertama['ti'] == 0:
            sisa = hasil[pertama['end']:].lstrip(' ,;:-')
            tok_sisa = re.findall(r'[\w-]+', sisa)
            if not tok_sisa or tok_sisa[0].lower() not in KATA_FUNGSI:
                hasil = rapikan_spasi(sisa)
                berubah = True
                continue
        break
    return rapikan_spasi(hasil)

def _unit_boilerplate(text: str, runon_words: int = 60, chunk_words: int = 40):
    """Pecah kalimat sangat panjang (ASR tanpa titik/kapital) jadi unit <=~40 kata
    sebelum klasifikasi boilerplate, supaya tidak ada kalimat raksasa yang terhapus."""
    units = []
    for s in split_sents(text):
        words = str(s).split()
        if len(words) > runon_words:
            n = -(-len(words) // chunk_words)
            size = -(-len(words) // n)
            units.extend(' '.join(words[i:i + size])
                         for i in range(0, len(words), size))
        else:
            units.append(s)
    return [u.strip() for u in units if u.strip()]


def remove_boilerplate(text: str) -> str:
    """Buang kalimat intro/outro/promo (salam, YouTube, Spotify, majalah Tempo, langganan).

    Bila transkrip utuh hanya berisi boilerplate, teks asli dikembalikan agar dokumen tidak kosong.
    """
    if not isinstance(text, str):
        return ""

    asli = text
    kalimat = _unit_boilerplate(text)
    sisa = [
        s for i, s in enumerate(kalimat)
        if not is_boilerplate_sentence(s, i, len(kalimat))
    ]
    if not sisa:                      # jaga-jaga: jangan sampai dokumen jadi kosong
        return asli

    potong = []
    for s in sisa:
        s2 = strip_boilerplate_spans(s) if ada_frasa_boilerplate(s) else s
        # kalau hasil potongan berubah jadi kalimat boilerplate utuh, buang juga
        if s2 != s and is_boilerplate_sentence(s2, 0, 1):
            continue
        # kalimat yang tidak berubah selalu dipertahankan; sisa potongan hanya dipakai bila masih bermakna
        if s2 == s or len(kata_isi(s2)) >= 3:
            potong.append(s2)

    hasil = rapikan_spasi(' '.join(potong))
    return hasil if hasil else asli

def preprocess_document(text: str, remove_fillers: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = unicode_normalize(text)
    text = unify_case(text)
    text, _removed_blocks = hapus_blok_berulang(text)
    text = clean_transcript_multi(text, remove_fillers=remove_fillers)
    text = remove_boilerplate(text)
    return clean_transcript_multi(text, remove_fillers=remove_fillers)

def fix_sentence_case(text: str) -> str:
    return re.sub(r"(^|[.!?]\s+)([a-z])",
                  lambda m: m.group(1) + m.group(2).upper(), text)

def segment_sentences(text: str, min_words: int = 4):
    if not text:
        return []
    out = []
    seen = set()
    for sent in _SENT_SPLIT.split(text):
        words = sent.split()
        if len(words) > 60:
            n = -(-len(words) // 40)
            size = -(-len(words) // n)
            subs = [" ".join(words[i:i + size])
                    for i in range(0, len(words), size)]
        else:
            subs = [sent]
        for seg in subs:
            seg = seg.strip()
            if not seg or _word_count(seg) < min_words:
                continue
            # abaikan beda kapital, spasi ganda, dan titik di akhir
            key = " ".join(seg.casefold().split()).rstrip(". ")
            if key in seen:
                continue
            seen.add(key)
            out.append(seg)
    return out


segment_sentences_ipy = segment_sentences
