import re
import unicodedata

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_FILLERS = [
    'eh', 'anu', 'apa namanya', 'emm', 'hmm', 'oh', 'gitu', 'gitu ya', 'kan ya', 'ah', 'kan', 'nih', 'tuh', 'sih', 'lah', 'loh', 'lho',
    'kok', 'dong', 'deh', 'em', 'ee', 'eee', 'ehm', 'eem',
]

NONSTANDARD_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\ufffd]")
KONTROL_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]")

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
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"([.,!?])\1+", r"\1", text)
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


BOILER_FORTE = re.compile(
    r"(?:as|wa)?salamualaikum|warahmatullahi|wabarakatuh|"
    r"bismillah(?:irrahmanirrahim)?|(?:sampai jumpa|sampai ketemu)(?:\s+lagi)?|"
    r"jumpa lagi|terima kasih (?:sudah|telah) (?:menonton|mendengarkan)|"
    r"saksikan terus|dukung terus jurnalisme|(?:cara (?:kita|kami) menjaga kewarasan)|"
    r"terima kasih sampai ketemu|waalaikumsalam", re.I)

BOILER_PROMO = re.compile(
    r"majalah tempo|tempo plus|berlangganan|langganan|subscribe|subcribe|"
    r"bajakan|hak cipta|tempo\.?\s*co|youtube|spotify|bocor alus politik|"
    r"link di deskripsi|jurnalisme (?:yang )?berkualitas", re.I)

BOILER_SPAN = re.compile("|".join([
    r"(?:saksikan terus|dukung terus jurnalisme)[^.!?]*",
    r"jangan lupa (?:untuk\s+)?(?:terus\s+)?(?:mendukung|like|subscribe|subcribe|share|komentar|follow)[^.!?]*",
    r"(?:inilah )?cara (?:kita|kami) menjaga kewarasan[^.!?]*(?:terima kasih)?(?:sampai (?:jumpa|ketemu)(?: lagi)?)?[^.!?]*",
    r"(?:baca|membaca|dibaca|bisa dibaca|baca selengkapnya)[^.!?]{0,50}majalah tempo",
    r"bocor alus (?:politik|explainer)", r"bocor harus politik",
    r"(?:as|wa)?salamualaikum(?:\s+warahmatullahi(?:\s+wabarakatuh)?)?",
    r"warahmatullahi(?:\s+wabarakatuh)?", r"wabarakatuh",
    r"bismillah(?:irrahmanirrahim)?",
    r"waalaikumsalam(?:\s+warahmatullahi(?:\s+wabarakatuh)?)?",
    r"(?:sampai jumpa|sampai ketemu)(?:\s+lagi)?",
    r"jumpa lagi(?:\s+(?:di|dengan|bersama)\b[^.,!?]{0,60})?",
    r"terima kasih (?:sudah|telah) (?:menonton|mendengarkan)",
    r"mendengarkannya di spotify",
    r"(?:you\s*tube[\s.]*tempo[\s.]*co|youtubetempo[\s.]*co)",
    r"\bspotify\b", r"mendukung jurnalisme(?:\s+(?:yang\s+)?berkualitas)?",
    r"jangan lewatkan konten\b[^.,!?]{0,40}", r"selamat menonton",
    r"(?:berlangganan|langganan) tempo plus", r"\btempo plus\b",
    r"\b(?:subscribe|subcribe)\b", r"\bbye(?:-bye)?\b", r"\bdadah\b",
    r"jangan (?:baca|sebarkan|sebarin)[^.!?]{0,90}(?:hak cipta|bajakan)[^.!?]{0,20}",
    r"konten bajakan", r"hak ciptanya?", r"\btempo\.?\s*co\b",
    r"\byoutube\b", r"link di deskripsi[^.!?]{0,30}",
]), re.I)

BOILER_STRONG_SPAN = re.compile(
    r"(?:saksikan terus|dukung terus jurnalisme|majalah tempo|"
    r"jangan lupa (?:untuk )?(?:terus )?(?:like|subscribe|subcribe|share|komentar|follow|mendukung)|"
    r"mendukung jurnalisme|jangan (?:baca|sebarkan|sebarin)|"
    r"berlangganan tempo plus|langganan tempo plus|instagram tempo|"
    r"tempo\.?\s*co|youtube tempo|bisa dibaca|dibaca|membaca|"
    r"baca selengkapnya|baca aja|baca laporan|klik di link)", re.I)

KATA_FUNGSI = set("""dan atau di ke dari yang ini itu juga hanya terus bisa kalian kamu kita
    teman-teman guys oke ya kan nah jadi untuk pada dengan saja aja tuh sih deh dong lah mantap
    terima kasih yuk yaudah nya the a an oleh sebagai kepada kami ayo mari silakan wajib klik link
    co jangan beberapa para semua setiap plus bye dadah sampai jumpa ketemu mendukung jurnalisme
    berkualitas berlangganan langganan tempo majalah podcast channel konten hak cipta bajakan""".split())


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


def is_boilerplate_sentence(kalimat, posisi, total_kalimat,
                            ambang=12, ambang_tepi=16):
    forte = bool(BOILER_FORTE.search(kalimat))
    promo = len(BOILER_PROMO.findall(kalimat))
    n_isi = len(kata_isi(kalimat))
    di_tepi = posisi <= 2 or posisi >= total_kalimat - 3
    return ((forte and n_isi <= ambang)
            or (promo >= 1 and n_isi <= 8)
            or (di_tepi and (forte or promo >= 1) and n_isi <= ambang_tepi)
            or (di_tepi and n_isi <= 2 and (promo >= 1 or forte)))


def strip_boilerplate_spans(kalimat):
    hasil, berubah = kalimat, True
    while berubah and hasil:
        berubah = False
        cocok = list(BOILER_SPAN.finditer(hasil))
        if not cocok:
            break
        kuat = [m for m in cocok if BOILER_STRONG_SPAN.match(hasil, m.start())]
        if kuat:
            m = kuat[-1]
            hasil, berubah = hasil[:m.start()] + " " + hasil[m.end():], True
            continue
        terakhir = cocok[-1]
        ekor = hasil[terakhir.end():]
        boleh_ekor = len(kata_isi(ekor)) <= 1 or (
            len(ekor.split()) <= 15
            and (BOILER_PROMO.search(ekor) or BOILER_FORTE.search(ekor)))
        if boleh_ekor and terakhir.start() >= len(hasil) * 0.25:
            hasil, berubah = hasil[:terakhir.start()], True
            continue
        pertama = cocok[0]
        awal = hasil[:pertama.start()]
        boleh_awal = len(kata_isi(awal)) <= 1 or (
            len(awal.split()) <= 15
            and (BOILER_PROMO.search(awal) or BOILER_FORTE.search(awal)))
        if boleh_awal and pertama.end() <= len(hasil) * 0.6:
            hasil, berubah = hasil[pertama.end():], True
    return rapikan_spasi(hasil)


def remove_boilerplate(text: str) -> str:
    if not isinstance(text, str):
        return ""
    asli = text
    kalimat = split_sents(text)
    sisa = [s for i, s in enumerate(kalimat)
            if not is_boilerplate_sentence(s, i, len(kalimat))]
    if not sisa:
        return asli
    potong = []
    for s in sisa:
        s2 = strip_boilerplate_spans(s) if BOILER_SPAN.search(s) else s
        if s2 == s or len(kata_isi(s2)) >= 3:
            potong.append(s2)
    hasil = rapikan_spasi(" ".join(potong))
    return hasil if hasil else asli


def preprocess_document(text: str, remove_fillers: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = unicode_normalize(text)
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
    for sent in _SENT_SPLIT.split(text):
        words = sent.split()
        if len(words) > 60:
            n = -(-len(words) // 40)
            size = -(-len(words) // n)
            subs = [" ".join(words[i:i + size])
                    for i in range(0, len(words), size)]
        else:
            subs = [sent]
        out.extend(seg.strip() for seg in subs if seg.strip())
    return [s for s in out if _word_count(s) >= min_words]


segment_sentences_ipy = segment_sentences