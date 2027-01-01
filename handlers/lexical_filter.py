#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LexiForge 12-Language Lexical Quality Filter & Normalizer
=========================================================
Shared by clean.py, clean_meanings.py, extractor.py, and nim_sql_sync.py.

Covers all 12 Glossa languages (DE, TR, EN, FR, ES, IT, PT, RO, LA, RU, SR, MK)
and all Glossa Prisma Domain enums.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Tuple

SUPPORTED_LANGS = ("DE", "TR", "EN", "FR", "ES", "IT", "PT", "RO", "LA", "RU", "SR", "MK")
VALID_LANGS = set(SUPPORTED_LANGS)

VALID_POS = {
    "NOUN", "VERB", "ADJECTIVE", "ADVERB", "PRONOUN", "PREPOSITION",
    "CONJUNCTION", "INTERJECTION", "ARTICLE", "NUMERAL", "PARTICLE",
    "PHRASE", "IDIOM", "PREFIX", "SUFFIX",
}

VALID_GENDER = {"MASCULINE", "FEMININE", "NEUTER", "COMMON", "AMBIGENERIC"}
VALID_ANIMACY = {"ANIMATE", "INANIMATE", "NOT_APPLICABLE"}
VALID_ASPECT = {"IMPERFECTIVE", "PERFECTIVE", "BIASPECTUAL"}
VALID_REGISTER = {
    "NEUTRAL", "FORMAL", "INFORMAL", "COLLOQUIAL", "SLANG",
    "ARCHAIC", "LITERARY", "TECHNICAL", "VULGAR",
}
VALID_SCRIPT = {"LATIN", "CYRILLIC", "LATIN_CYRILLIC"}
VALID_LEVEL = {"A1", "A2", "B1", "B2", "C1", "C2", "UNKNOWN"}

# ─── Slug Constants & Maps (1-to-1 port of src/utils/slug.js) ──────────────────
MAX_SLUG_LENGTH = 200
MAX_BASE_LENGTH = 190
FALLBACK_SLUG = "term"
SLUG_FORMAT = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

# German: umlauts expand (ä -> ae) instead of stripping to the base vowel.
DE_MAP: Dict[str, str] = {
    "ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue",
    "ß": "ss", "ẞ": "SS",
}

# Turkish: handled before lowercasing so İ/I behave correctly.
TR_MAP: Dict[str, str] = {
    "ç": "c", "Ç": "C", "ğ": "g", "Ğ": "G", "ı": "i", "I": "I", "İ": "I",
    "ö": "o", "Ö": "O", "ş": "s", "Ş": "S", "ü": "u", "Ü": "U",
}

# Applied to every language (after lowercasing). Letters that NFD cannot decompose.
LATIN_SPECIAL_MAP: Dict[str, str] = {
    "ß": "ss", "ı": "i", "æ": "ae", "œ": "oe", "ø": "o", "đ": "dj", "ð": "d",
    "þ": "th", "ł": "l", "ŀ": "l", "ħ": "h", "ŧ": "t", "ĸ": "k", "ŋ": "ng",
}

# Cyrillic transliteration: Russian + Serbian + Macedonian (+ common Ukrainian/Belarusian).
CYRILLIC_MAP: Dict[str, str] = {
    # Russian base alphabet
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    # Serbian
    "ђ": "dj", "ј": "j", "љ": "lj", "њ": "nj", "ћ": "c", "џ": "dz",
    # Macedonian
    "ѓ": "gj", "ќ": "kj", "ѕ": "dz", "ѐ": "e", "ѝ": "i",
    # Ukrainian / Belarusian (defensive; content may contain them)
    "є": "ye", "і": "i", "ї": "yi", "ґ": "g", "ў": "u",
}

# Display-oriented Cyrillic -> Latin romanization overrides for SR/MK
_CYRILLIC_DISPLAY_RU: Dict[str, str] = dict(CYRILLIC_MAP)
_CYRILLIC_DISPLAY_SR: Dict[str, str] = {
    **CYRILLIC_MAP,
    "ж": "ž", "х": "h", "ц": "c", "ч": "č", "ш": "š",
    "ђ": "đ", "ј": "j", "љ": "lj", "њ": "nj", "ћ": "ć", "џ": "dž",
}
_CYRILLIC_DISPLAY_MK: Dict[str, str] = {
    **CYRILLIC_MAP,
    "ж": "ž", "х": "h", "ц": "c", "ч": "č", "ш": "š",
    "ѓ": "ǵ", "ќ": "ḱ", "ѕ": "dz", "љ": "lj", "њ": "nj", "џ": "dž",
}


def _apply_char_map(s: str, char_map: Dict[str, str]) -> str:
    return "".join(char_map.get(ch, ch) for ch in s)


def _trim_dashes(s: str) -> str:
    s = re.sub(r"-{2,}", "-", s)
    s = re.sub(r"^-+", "", s)
    return re.sub(r"-+$", "", s)


def slugify_term(text: Any, lang: str = "") -> str:
    """
    Build a deterministic ASCII slug ([a-z0-9-]) for a term.
    Exact 1-to-1 Python port of src/utils/slug.js (slugifyTerm).
    """
    if text is None:
        return FALLBACK_SLUG
    code = str(lang or "").strip().upper()
    s = unicodedata.normalize("NFC", str(text))

    if code == "DE":
        s = _apply_char_map(s, DE_MAP)
    elif code == "TR":
        s = _apply_char_map(s, TR_MAP)

    # "İ".lower() yields "i" + combining dot; normalise it first for every language.
    s = s.replace("İ", "I").replace("ẞ", "SS").lower()
    s = _apply_char_map(s, LATIN_SPECIAL_MAP)
    s = _apply_char_map(s, CYRILLIC_MAP)

    # Strip remaining diacritics (FR/ES/IT/PT/RO/LA/SR-Latin): é -> e, ș -> s, č -> c ...
    s = re.sub(r"[\u0300-\u036f]", "", unicodedata.normalize("NFD", s))

    # Apostrophes join words ("aujourd'hui" -> "aujourdhui").
    s = re.sub(r"['’ʼ`´]", "", s)
    s = _trim_dashes(re.sub(r"[^a-z0-9]+", "-", s))

    if len(s) > MAX_BASE_LENGTH:
        s = _trim_dashes(s[:MAX_BASE_LENGTH])
    return s or FALLBACK_SLUG


LANG_DISPLAY_TO_CODE = {
    "almanca": "DE", "german": "DE", "deutsch": "DE", "de": "DE",
    "türkçe": "TR", "turkce": "TR", "turkish": "TR", "tr": "TR",
    "ingilizce": "EN", "english": "EN", "en": "EN",
    "fransızca": "FR", "fransizca": "FR", "french": "FR", "français": "FR", "fr": "FR",
    "ispanyolca": "ES", "spanish": "ES", "español": "ES", "es": "ES",
    "italyanca": "IT", "italian": "IT", "italiano": "IT", "it": "IT",
    "portekizce": "PT", "portuguese": "PT", "português": "PT", "pt": "PT",
    "romence": "RO", "rumence": "RO", "romanian": "RO", "română": "RO", "ro": "RO",
    "latince": "LA", "latin": "LA", "la": "LA",
    "rusça": "RU", "rusca": "RU", "russian": "RU", "русский": "RU", "ru": "RU",
    "sırpça": "SR", "sirpca": "SR", "serbian": "SR", "српски": "SR", "sr": "SR",
    "makedonca": "MK", "macedonian": "MK", "македонски": "MK", "mk": "MK",
}

POS_LABEL_TO_ENUM = {
    "n.": "NOUN", "n": "NOUN", "noun": "NOUN", "isim": "NOUN", "substantiv": "NOUN",
    "v.": "VERB", "v": "VERB", "verb": "VERB", "fiil": "VERB",
    "adj.": "ADJECTIVE", "adj": "ADJECTIVE", "adjective": "ADJECTIVE", "sıfat": "ADJECTIVE",
    "adv.": "ADVERB", "adv": "ADVERB", "adverb": "ADVERB", "zarf": "ADVERB",
    "pron.": "PRONOUN", "pron": "PRONOUN", "pronoun": "PRONOUN", "zamir": "PRONOUN",
    "prep.": "PREPOSITION", "prep": "PREPOSITION", "preposition": "PREPOSITION", "edat": "PREPOSITION",
    "conj.": "CONJUNCTION", "conj": "CONJUNCTION", "conjunction": "CONJUNCTION", "bağlaç": "CONJUNCTION",
    "int.": "INTERJECTION", "interj.": "INTERJECTION", "interjection": "INTERJECTION", "ünlem": "INTERJECTION",
    "art.": "ARTICLE", "article": "ARTICLE", "artikel": "ARTICLE",
    "num.": "NUMERAL", "num": "NUMERAL", "numeral": "NUMERAL", "sayı": "NUMERAL",
    "part.": "PARTICLE", "part": "PARTICLE", "particle": "PARTICLE",
    "phr.": "PHRASE", "phr": "PHRASE", "phrase": "PHRASE", "ifade": "PHRASE",
    "idiom": "IDIOM", "deyim": "IDIOM",
    "prefix": "PREFIX", "pref.": "PREFIX", "öneki": "PREFIX",
    "suffix": "SUFFIX", "suf.": "SUFFIX", "soneki": "SUFFIX",
}

DOMAIN_TR_TO_ENUM = {
    "genel": "GENERAL", "tıp": "MEDICAL", "hukuk": "LEGAL", "teknik": "TECHNICAL",
    "akademik": "ACADEMIC", "felsefe": "PHILOSOPHY", "ticaret": "BUSINESS",
    "edebiyat": "LITERATURE", "bilim": "SCIENCE", "politika": "POLITICS",
    "din": "RELIGION", "askeri": "MILITARY", "spor": "SPORTS", "müzik": "MUSIC",
    "sanat": "ART", "mimarlık": "ARCHITECTURE", "gastronomi": "GASTRONOMY",
    "tarım": "AGRICULTURE", "matematik": "MATHEMATICS", "kimya": "CHEMISTRY",
    "fizik": "PHYSICS", "biyoloji": "BIOLOGY", "coğrafya": "GEOGRAPHY",
    "tarih": "HISTORY", "psikoloji": "PSYCHOLOGY", "sosyoloji": "SOCIOLOGY",
    "eğitim": "EDUCATION", "dilbilim": "LINGUISTICS", "bilişim": "COMPUTER_SCIENCE",
    "ekonomi": "ECONOMICS", "mühendislik": "ENGINEERING", "çevre": "ENVIRONMENTAL",
    "medya": "MEDIA", "moda": "FASHION", "ulaşım": "TRANSPORT",
    "gündelik": "COLLOQUIAL", "argo": "SLANG", "resmi": "FORMAL",
    "arkaik": "ARCHAIC", "astronomi": "ASTRONOMY", "eczacılık": "PHARMACY",
    "teoloji": "THEOLOGY", "anatomi": "ANATOMY", "zooloji": "ZOOLOGY",
    "botanik": "BOTANY", "mineraloji": "MINERALOGY", "meteoroloji": "METEOROLOGY",
    "elektronik": "ELECTRONICS", "telekom": "TELECOMMUNICATIONS",
    "havacılık": "AVIATION", "denizcilik": "MARITIME", "otomotiv": "AUTOMOTIVE",
    "tekstil": "TEXTILE", "matbaacılık": "PRINTING", "fotoğrafçılık": "PHOTOGRAPHY",
    "sinema": "CINEMA", "tiyatro": "THEATER", "dans": "DANCE",
    "mutfak": "CUISINE", "turizm": "TOURISM", "diplomasi": "DIPLOMACY",
    "pedagoji": "PEDAGOGY", "retorik": "RHETORIC", "mitoloji": "MYTHOLOGY",
}

VALID_DOMAIN = {
    "GENERAL", "MEDICAL", "LEGAL", "TECHNICAL", "ACADEMIC", "PHILOSOPHY",
    "BUSINESS", "LITERARY", "LITERATURE", "SCIENCE", "POLITICS", "RELIGION",
    "MILITARY", "SPORTS", "MUSIC", "ART", "ARCHITECTURE", "GASTRONOMY",
    "AGRICULTURE", "MATHEMATICS", "CHEMISTRY", "PHYSICS", "BIOLOGY",
    "GEOGRAPHY", "HISTORY", "PSYCHOLOGY", "SOCIOLOGY", "EDUCATION",
    "LINGUISTICS", "COMPUTER_SCIENCE", "ECONOMICS", "ENGINEERING",
    "ENVIRONMENTAL", "MEDIA", "FASHION", "TRANSPORT", "COLLOQUIAL",
    "SLANG", "FORMAL", "ARCHAIC", "ASTRONOMY", "MEDICINE", "PHARMACY",
    "THEOLOGY", "ANATOMY", "ZOOLOGY", "BOTANY", "MINERALOGY",
    "METEOROLOGY", "ELECTRONICS", "TELECOMMUNICATIONS", "AVIATION",
    "MARITIME", "AUTOMOTIVE", "TEXTILE", "PRINTING", "PHOTOGRAPHY",
    "CINEMA", "THEATER", "DANCE", "CUISINE", "TOURISM", "DIPLOMACY",
    "PEDAGOGY", "RHETORIC", "MYTHOLOGY",
}

DOMAIN_SYNONYMS = {
    "SPACE": "ASTRONOMY", "ASTROPHYSICS": "ASTRONOMY", "COSMOS": "ASTRONOMY",
    "ARMY": "MILITARY", "WARFARE": "MILITARY", "DEFENSE": "MILITARY", "NAVY": "MILITARY",
    "LAW": "LEGAL", "JURISPRUDENCE": "LEGAL", "CRIMINAL": "LEGAL",
    "TECH": "TECHNICAL", "TECHNOLOGY": "TECHNICAL",
    "IT": "COMPUTER_SCIENCE", "SOFTWARE": "COMPUTER_SCIENCE", "INFORMATICS": "COMPUTER_SCIENCE",
    "HEALTH": "MEDICAL", "CLINICAL": "MEDICAL", "MEDICINE": "MEDICAL",
    "COMMERCE": "BUSINESS", "FINANCE": "ECONOMICS",
    "ECOLOGY": "ENVIRONMENTAL", "NATURE": "BIOLOGY", "GRAMMAR": "LINGUISTICS",
    "COOKING": "CUISINE", "FOOD": "GASTRONOMY",
}

LANGUAGE_ARTICLE_RULES = {
    "DE": {
        "articles": {"der", "die", "das", "der/die", "der/das", "die/das", "der/die/das"},
        "genders": {"MASCULINE", "FEMININE", "NEUTER"},
        "a2g": {"der": "MASCULINE", "die": "FEMININE", "das": "NEUTER"},
    },
    "FR": {"articles": {"le", "la", "l'", "les", "le/la"}, "genders": {"MASCULINE", "FEMININE", "COMMON"}, "a2g": {"le": "MASCULINE", "la": "FEMININE"}},
    "ES": {"articles": {"el", "la", "los", "las", "el/la"}, "genders": {"MASCULINE", "FEMININE", "COMMON"}, "a2g": {"el": "MASCULINE", "la": "FEMININE"}},
    "IT": {"articles": {"il", "lo", "la", "l'", "i", "gli", "le", "il/la"}, "genders": {"MASCULINE", "FEMININE", "COMMON"}, "a2g": {"il": "MASCULINE", "lo": "MASCULINE", "la": "FEMININE"}},
    "PT": {"articles": {"o", "a", "os", "as", "o/a"}, "genders": {"MASCULINE", "FEMININE", "COMMON"}, "a2g": {"o": "MASCULINE", "a": "FEMININE"}},
    "RO": {"articles": {"un", "o"}, "genders": {"MASCULINE", "FEMININE", "NEUTER", "AMBIGENERIC"}, "a2g": {}},
    "LA": {"articles": set(), "genders": {"MASCULINE", "FEMININE", "NEUTER", "COMMON"}, "a2g": {}},
    "RU": {"articles": set(), "genders": {"MASCULINE", "FEMININE", "NEUTER", "COMMON"}, "a2g": {}},
    "SR": {"articles": set(), "genders": {"MASCULINE", "FEMININE", "NEUTER"}, "a2g": {}},
    "MK": {"articles": set(), "genders": {"MASCULINE", "FEMININE", "NEUTER"}, "a2g": {}},
    "TR": {"articles": set(), "genders": set(), "a2g": {}},
    "EN": {"articles": set(), "genders": set(), "a2g": {}},
}

POS_GARBAGE_ARTICLES = {"f", "m", "n", "s", "adj", "adv", "v", "is", "pl", "pron", "prep", "gsz"}

# ─── Headword Regexes ─────────────────────────────────────────────────────────
_LETTER_CLASS = r"A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşüÀ-ÿ\u0400-\u04FF"
_LOWER_CLASS = r"a-zäöüßçğıöşüà-ÿ\u0430-\u044F\u0451-\u045F"

RE_ORDINAL_OR_BARE_NUM = re.compile(
    r"^\s*\d+(?:[.,]\d+)*\s*(?:st|nd|rd|th|['’]?(?:inci|ıncı|uncu|üncü|nci|ncı|ncu|ncü)|\.|°|%)?\s*$",
    re.IGNORECASE,
)
RE_PURE_NUM_PUNCT = re.compile(r"^[0-9\W_]+$")
# Running PDF dictionary headers like "136brodeln –B ruc h" or "152dampfen –d ann"
RE_PDF_RUNNING_HEADER = re.compile(
    r"^\s*\d{1,4}\s*[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşü]{2,}.*[–—]\s*[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşü\s]{2,}\s*$"
)
# Glued leading PDF page numbers like "107Cam elması" or "150daher" (NOT "10-Cent-Münze" or "1,2-Butadien")
RE_GLUED_PAGE_NUM = re.compile(
    r"^(?P<num>\d{2,4})(?=[A-ZÇĞİÖŞÜa-zçğıöşüÄÖÜäöüß\u0400-\u04FF]{3,})(?!\s*[-,])"
)
# Glued OCR notes like "(0. PI.) Ehrenhaftigkeit" or "(o. Pl.) ..."
RE_LEADING_OCR_NOTE = re.compile(
    r"^\(\s*(?:0|o)\.\s*P[lI]\.?\s*\)\s*", re.IGNORECASE
)
RE_LEADING_ZERO_FRAGMENT = re.compile(r"^0(?:\s+[^\d]|$)|^0\d\s+olan$", re.IGNORECASE)
RE_METADATA_PAGE = re.compile(
    r"^(?:seite|page|sayfa)\s*\d+\b|^(?:inhaltsverzeichnis|projektleitung|alle rechte vorbehalten|lektorat)$|^©\s*\d{4}",
    re.IGNORECASE,
)

# Junk delete patterns
RE_FILENAME_ARTIFACT = re.compile(r"_[A-Z]{2}_|(?i:Wahrig|_Wtb\b)")
RE_PURE_PARENTHETICAL = re.compile(r"^\([^)]+\)$")
RE_ISOLATED_SINGLE_LETTER = re.compile(r"(?:^|\s)[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşü](?:\s|$)")
RE_BROKEN_AFFIX_FRAGMENT = re.compile(
    r"^-[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşü]{1,3}\s*\([IVX0-9]+\)$"
    r"|^[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşü]{1,3}-\s*\([IVX0-9]+\)$"
    r"|^[a-zäöüßçğıöşü]-\s*(?:[IVX]+|\d+)$"
    r"|^[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşü]-\s*(?:II|III|IV|VI|VII|VIII|IX|X)\b",
    re.IGNORECASE,
)

# Valid bound morpheme affixes (PREFIX / SUFFIX)
RE_PREFIX_MORPHEME = re.compile(r"^[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşü]{2,}-$")
RE_SUFFIX_MORPHEME = re.compile(r"^-[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşü]{2,}$")

# Inline (=...) usage note extraction
RE_INLINE_EQ_NOTE = re.compile(r"\s*\(\s*=\s*([^)]+?)\s*\)")

# Trailing homograph digits glued to >= 2 letters (non-all-caps, non-CEFR)
RE_TRAILING_HOMOGRAPH_DIGIT = re.compile(
    rf"^(?P<base>[{_LETTER_CLASS}]{{2,}})[1-9]+$"
)

# Parenthetical register/usage tags
_REGISTER_TAG_PATTERNS: List[Tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\s*\(\s*(?:ugs\.?|umgangsspr\.?)\s*\)", re.IGNORECASE), "register", "COLLOQUIAL"),
    (re.compile(r"\s*\(\s*geh\.?\s*veral-?tet\.?\s*\)", re.IGNORECASE), "register", "ARCHAIC"),
    (re.compile(r"\s*\(\s*veral-?t(?:et)?\.?\s*\)", re.IGNORECASE), "register", "ARCHAIC"),
    (re.compile(r"\s*\(\s*geh\.?\s*\)", re.IGNORECASE), "register", "FORMAL"),
    (re.compile(r"\s*\(\s*vulg\.?\s*\)", re.IGNORECASE), "register", "VULGAR"),
    (re.compile(r"\s*\(\s*fam\.?\s*\)", re.IGNORECASE), "register", "INFORMAL"),
    (re.compile(r"\s*\(\s*scherzh\.?:?\s*\)", re.IGNORECASE), "tag", "scherzhaft"),
    (re.compile(r"\s*\(\s*(?:0|o)\.\s*P[lI]\.?\s*\)", re.IGNORECASE), "tag", "uncountable"),
]

# Exceptions that are genuine words/compounds/codes even though they contain/start with digits
VALID_DIGIT_COMPOUND_RE = re.compile(
    r"^(?:"
    r"\d+(?:,\d+)*-[A-Za-zÄÖÜäöüß][-‑A-Za-zÄÖÜäöüß]*"
    r"|\d+\s*-\s*[A-Za-zÄÖÜäöüß][-‑A-Za-zÄÖÜäöüß]*"
    r"|\d+‑[A-Za-zÄÖÜäöüß][-‑A-Za-zÄÖÜäöüß]*"
    r"|\d+\.\s*(?:Januar|Februar|März|April|Mai|Juni|Juli|August|September|Oktober|November|Dezember|January|February|March|April|May|June|July|August|September|October|November|December|Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık)"
    r"|(?:um\s+)?\d{1,2}\s+Uhr(?:\s+.*)?"
    r"|\d+\s+minutes\s+of\s+fame"
    r"|\d{2,4}s"
    r"|[A-Z]{1,6}-\d{1,5}[A-Za-z]?"
    r"|[A-C][12]"
    r"|[A-Z]{1,3}\d{1,2}"
    r"|(?:[A-Z][a-z]?\d+)+[A-Z][a-z]?\d*"
    r"|\d{1,2}[A-Za-z]"
    r"|\d{1,2}mo"
    r"|24/7|9/11"
    r"|[A-ZÄÖÜ][A-Za-zÄÖÜäöüß]{2,}(?:\s+[A-Za-zÄÖÜäöüß]{2,})*\s+\d{1,3}"
    r")$",
    re.IGNORECASE,
)

# Strict case-sensitive check for chemical formulas / uppercase acronyms with digits
_RE_UPPER_CODE = re.compile(
    r"^(?:[A-C][12]|[A-Z]{1,3}\d{1,2}|(?:[A-Z][a-z]?\d+)+[A-Z][a-z]?\d*|\d{1,2}[A-Z]|[A-Z]{1,6}-\d{1,5}[A-Za-z]?)$"
)


def is_protected_headword(text: str) -> bool:
    """Return True if headword matches a valid digit-containing chemical/date/time/compound/code pattern."""
    raw = re.sub(r"\s+", " ", (text or "")).strip()
    if not raw:
        return False
    if RE_METADATA_PAGE.match(raw) or RE_FILENAME_ARTIFACT.search(raw) or "@" in raw:
        return False
    if _RE_UPPER_CODE.match(raw):
        return True
    # Guard against lowercase-only words like "boot2", "keel2", "esrar1" or capitalized "Anlage1"
    # matching the case-insensitive [A-Z]{1,3}\d{1,2} branch.
    if re.match(rf"^[{_LETTER_CLASS}]{{2,}}[1-9]+$", raw) and not re.match(r"^[A-Ca-c][12]$", raw):
        return False
    return bool(VALID_DIGIT_COMPOUND_RE.match(raw))


def classify_affix(text: str, pos: str | None = None) -> str | None:
    """Return 'PREFIX' or 'SUFFIX' for valid bound morphemes lacking affix POS."""
    pos_norm = (pos or "").strip().upper() or None
    if pos_norm in {"PREFIX", "SUFFIX"}:
        return None
    raw = (text or "").strip()
    if not raw:
        return None
    if RE_PREFIX_MORPHEME.match(raw):
        return "PREFIX"
    if RE_SUFFIX_MORPHEME.match(raw):
        return "SUFFIX"
    return None


def normalize_domain(raw_domain: Any, fallback: str = "GENERAL") -> str:
    if not raw_domain:
        return fallback
    low = str(raw_domain).strip().lower()
    if low in DOMAIN_TR_TO_ENUM:
        return DOMAIN_TR_TO_ENUM[low]
    key = re.sub(r"[^A-Z0-9]+", "_", str(raw_domain).upper().strip()).strip("_")
    key = DOMAIN_SYNONYMS.get(key, key)
    return key if key in VALID_DOMAIN else fallback


def is_junk_meaning(meaning: str, term_text: str = "") -> bool:
    m = (meaning or "").strip()
    if not m or m.lower() in {"null", "none", "n/a", "-", "—", "undefined"}:
        return True
    if RE_ORDINAL_OR_BARE_NUM.match(m) or RE_PURE_NUM_PUNCT.match(m):
        return True
    if term_text and m.lower() == term_text.strip().lower():
        return True
    return False


def _is_broken_ocr_pipe(raw: str) -> bool:
    if "|" not in raw:
        return False
    if " " not in raw:
        return False
    if raw.count("|") >= 2:
        return True
    return bool(RE_ISOLATED_SINGLE_LETTER.search(raw))


def extract_headword_metadata(
    text: str,
    lang: str = "DE",
    pos: str | None = None,
    definitions: List[dict] | None = None,
) -> Dict[str, Any]:
    """
    Classify a headword and extract cleaned text, register, context tags,
    inline usage note, and suggested affix POS.

    Returns:
        {
            "action": "keep" | "clean" | "delete",
            "cleaned_text": str,
            "reasons": list[str],
            "register": str | None,
            "context_tags": list[str],
            "usage_note": str | None,
            "suggested_pos": str | None,
        }
    """
    raw = re.sub(r"\s+", " ", (text or "")).strip()
    result: Dict[str, Any] = {
        "action": "keep",
        "cleaned_text": raw,
        "reasons": [],
        "register": None,
        "context_tags": [],
        "usage_note": None,
        "suggested_pos": None,
    }
    if not raw:
        result["action"] = "delete"
        result["reasons"] = ["empty"]
        return result

    # Hard OCR / filename / artifact delete rules (before protection checks)
    if RE_FILENAME_ARTIFACT.search(raw):
        result["action"] = "delete"
        result["reasons"] = ["filename_or_edition_artifact"]
        return result
    if "@" in raw:
        result["action"] = "delete"
        result["reasons"] = ["ocr_at_artifact"]
        return result
    if _is_broken_ocr_pipe(raw):
        result["action"] = "delete"
        result["reasons"] = ["broken_ocr_pipe"]
        return result
    if RE_PURE_PARENTHETICAL.match(raw):
        result["action"] = "delete"
        result["reasons"] = ["pure_parenthetical"]
        return result
    if RE_BROKEN_AFFIX_FRAGMENT.match(raw):
        result["action"] = "delete"
        result["reasons"] = ["broken_affix_fragment"]
        return result

    # Check protected valid digit/chemical/compound terms
    if is_protected_headword(raw):
        result["suggested_pos"] = classify_affix(raw, pos)
        return result

    # Valid bound morpheme affixes (e.g. pneumo-, Nano-, -köpfig)
    affix_pos = classify_affix(raw, pos)
    if affix_pos is not None:
        result["suggested_pos"] = affix_pos
        return result

    delete_reasons: List[str] = []
    if RE_ORDINAL_OR_BARE_NUM.match(raw):
        delete_reasons.append("ordinal_or_bare_number")
    elif RE_PURE_NUM_PUNCT.match(raw):
        delete_reasons.append("pure_symbol_or_numeric")
    elif RE_PDF_RUNNING_HEADER.match(raw):
        delete_reasons.append("pdf_running_header")
    elif RE_METADATA_PAGE.match(raw):
        delete_reasons.append("metadata_or_page")
    elif RE_LEADING_ZERO_FRAGMENT.match(raw):
        delete_reasons.append("ocr_zero_fragment")

    if delete_reasons:
        result["action"] = "delete"
        result["reasons"] = delete_reasons
        return result

    # Single-letter alphabet section headers ("A".."Z", "u") unless genuine 1-letter valid word with real defs
    if len(raw) == 1:
        def_meanings = [
            (d.get("meaning") or "").strip().lower()
            for d in (definitions or [])
            if isinstance(d, dict)
        ]
        non_echo_meanings = [
            m for m in def_meanings
            if m and m not in {raw.lower(), "ß", "ẞ", f"{raw.lower()} harfi"} and not RE_PURE_NUM_PUNCT.match(m)
        ]
        if not non_echo_meanings:
            result["action"] = "delete"
            result["reasons"] = ["single_char_header"]
            return result
        if pos in {"ARTICLE", "PRONOUN", "PREPOSITION", "CONJUNCTION", "INTERJECTION", "PARTICLE", "SUFFIX", "PREFIX"}:
            return result
        if (lang == "EN" and raw in {"a", "I"}) or (lang == "TR" and raw in {"o"}) or (
            lang in {"FR", "ES", "IT", "PT", "RO", "LA", "RU", "SR", "MK"} and raw.islower()
        ):
            return result
        if all(len(m) <= 2 for m in non_echo_meanings):
            result["action"] = "delete"
            result["reasons"] = ["single_char_header"]
            return result
        if lang in {"DE", "EN"} and pos in {None, "NOUN", "ADJECTIVE"} and not any(len(m) >= 5 for m in non_echo_meanings):
            result["action"] = "delete"
            result["reasons"] = ["single_char_nonword"]
            return result

    cleaned = raw
    clean_reasons: List[str] = []
    register: str | None = None
    context_tags: List[str] = []
    notes: List[str] = []

    # 1. Leading OCR "(0. Pl.)" / "(o. Pl.)" note
    if RE_LEADING_OCR_NOTE.match(cleaned):
        cleaned = RE_LEADING_OCR_NOTE.sub("", cleaned).strip()
        clean_reasons.append("stripped_leading_ocr_note")
        if "uncountable" not in context_tags:
            context_tags.append("uncountable")

    # 2. Inline (=...) usage notes (e.g. "Abamper (=10 amper)")
    if RE_INLINE_EQ_NOTE.search(cleaned):
        for m in RE_INLINE_EQ_NOTE.finditer(cleaned):
            note_body = re.sub(r"\s+", " ", m.group(1)).strip()
            if note_body:
                notes.append(f"= {note_body}")
        cleaned = RE_INLINE_EQ_NOTE.sub("", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        clean_reasons.append("extracted_inline_note")

    # 3. Parenthetical register / usage tags
    for pat, kind, val in _REGISTER_TAG_PATTERNS:
        if pat.search(cleaned):
            cleaned = pat.sub("", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            if kind == "register":
                if register is None:
                    register = val
                clean_reasons.append("extracted_register_tag")
            else:
                if val not in context_tags:
                    context_tags.append(val)
                clean_reasons.append("extracted_usage_tag")

    # 4. Glued leading PDF page number (e.g. "107Cam elması")
    if RE_GLUED_PAGE_NUM.match(cleaned) and not is_protected_headword(cleaned):
        candidate = RE_GLUED_PAGE_NUM.sub("", cleaned).strip()
        if len(candidate) >= 3:
            cleaned = candidate
            clean_reasons.append("stripped_glued_page_number")

    # 5. Stray outer brackets/bullets/pipes
    bracket_clean = re.sub(r"^\s*[\[\]{}|<>•*]+|[\[\]{}|<>•*]+\s*$", "", cleaned).strip()
    if bracket_clean and bracket_clean != cleaned:
        cleaned = bracket_clean
        clean_reasons.append("stripped_stray_brackets")

    # 6. Syllable-divider pipe(s) inside an otherwise normal word (e.g. "ab|messen" -> "abmessen")
    if "|" in cleaned and " " not in cleaned and re.match(rf"^[{_LETTER_CLASS}|()-]+$", cleaned):
        cleaned = cleaned.replace("|", "").strip()
        clean_reasons.append("stripped_syllable_pipe")

    # 7. Trailing homograph digits glued to >= 2 letters (NEVER touch protected codes/CEFR/chemicals)
    if not is_protected_headword(cleaned):
        hm = RE_TRAILING_HOMOGRAPH_DIGIT.match(cleaned)
        if hm:
            base = hm.group("base")
            is_all_upper = base.isupper()
            is_cefr_lower = bool(re.match(r"^[a-c][12]$", cleaned))
            if not is_all_upper and not is_cefr_lower:
                cleaned = base
                clean_reasons.append("stripped_homograph_digit")

    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned or RE_ORDINAL_OR_BARE_NUM.match(cleaned) or RE_PURE_NUM_PUNCT.match(cleaned):
        result["action"] = "delete"
        result["cleaned_text"] = raw
        result["reasons"] = clean_reasons + ["became_empty_or_numeric"]
        return result

    result["cleaned_text"] = cleaned
    result["register"] = register
    result["context_tags"] = context_tags
    result["usage_note"] = "; ".join(notes) if notes else None
    result["suggested_pos"] = classify_affix(cleaned, pos)
    if cleaned != raw or clean_reasons:
        result["action"] = "clean"
        result["reasons"] = list(dict.fromkeys(clean_reasons))
    return result


def classify_headword(
    text: str,
    lang: str = "DE",
    pos: str | None = None,
    definitions: List[dict] | None = None,
) -> Tuple[str, str, List[str]]:
    """
    Classify a dictionary headword as ("keep" | "clean" | "delete", cleaned_text, reasons).
    Delegates to extract_headword_metadata for full rule parity.
    """
    meta = extract_headword_metadata(text, lang=lang, pos=pos, definitions=definitions)
    return meta["action"], meta["cleaned_text"], meta["reasons"]


# ─── Zero-LLM Deterministic Linguistic Helpers ────────────────────────────────
_TR_BACK_VOWELS = set("aıou")
_TR_FRONT_VOWELS = set("eiöü")
_TR_ROUND_VOWELS = set("oöuü")
_TR_ALL_VOWELS = _TR_BACK_VOWELS | _TR_FRONT_VOWELS
_TR_SOFTEN_MAP = {"p": "b", "ç": "c", "t": "d", "k": "ğ"}
_TR_MONO_SOFTEN_STEMS = {"kap", "cep", "dip", "uç", "güç", "taç", "yurt", "dört", "kurt", "çok", "gök"}


def compute_tr_vowel_harmony(word: str) -> str | None:
    """
    Analyze Turkish last-syllable vowel harmony (kalın/ince, düz/yuvarlak)
    and final consonant softening tendency (p→b, ç→c, t→d, k→ğ).
    Returns concise note like "kalın-düz (a/ı); yumuşama: k→ğ" or None if no Turkish vowel.
    """
    if not word:
        return None
    norm = str(word).strip().replace("I", "ı").replace("İ", "i").lower()
    tokens = re.findall(r"[a-zçğıöşü]+", norm)
    if not tokens:
        return None
    last_tok = tokens[-1]
    vowels = [ch for ch in last_tok if ch in _TR_ALL_VOWELS]
    if not vowels:
        return None

    lv = vowels[-1]
    is_back = lv in _TR_BACK_VOWELS
    is_round = lv in _TR_ROUND_VOWELS

    if is_back and not is_round:
        note = "kalın-düz (a/ı)"
    elif is_back and is_round:
        note = "kalın-yuvarlak (o/u)"
    elif not is_back and not is_round:
        note = "ince-düz (e/i)"
    else:
        note = "ince-yuvarlak (ö/ü)"

    last_ch = last_tok[-1]
    if last_ch in _TR_SOFTEN_MAP:
        is_verb_inf = last_tok.endswith(("mek", "mak")) and len(vowels) >= 2
        if (len(vowels) >= 2 and not is_verb_inf) or last_tok in _TR_MONO_SOFTEN_STEMS:
            note += f"; yumuşama: {last_ch}→{_TR_SOFTEN_MAP[last_ch]}"

    return note


def transliterate_cyrillic(word: str, lang: str = "RU") -> str | None:
    """
    Deterministic Cyrillic -> Latin romanization for RU, SR, MK.
    Returns None if input contains no Cyrillic characters.
    """
    if not word:
        return None
    s = unicodedata.normalize("NFC", str(word)).strip()
    if not s or not _RE_CYRILLIC.search(s):
        return None

    code = (lang or "RU").strip().upper()
    if code == "SR":
        cmap = _CYRILLIC_DISPLAY_SR
    elif code == "MK":
        cmap = _CYRILLIC_DISPLAY_MK
    else:
        cmap = _CYRILLIC_DISPLAY_RU

    # Determine whether cased letters are all-uppercase for proper multi-char output (e.g. Ш -> SH vs Sh)
    cased = [ch for ch in s if ch.isalpha()]
    all_upper = bool(cased) and all(ch.isupper() for ch in cased)

    out: List[str] = []
    for ch in s:
        low = ch.lower()
        if low in cmap:
            rep = cmap[low]
            if ch.isupper() and rep:
                rep = rep.upper() if all_upper else rep.capitalize()
            out.append(rep)
        else:
            out.append(ch)
    res = "".join(out).strip()
    return res or None


_CONJ_SIMPLE_MAP = {
    "WEAK": "WEAK",
    "STRONG": "STRONG",
    "REGULAR": "REGULAR",
    "IRREGULAR": "IRREGULAR",
    "MIXED": "MIXED",
    "REGULAR_STRONG": "REGULAR_STRONG",
    "REGULAR_WEAK": "REGULAR_WEAK",
    "SEPARABLE": "SEPARABLE",
    "INSEPARABLE": "INSEPARABLE",
    "REFLEXIVE": "REFLEXIVE",
    "MODAL": "MODAL",
    "AUXILIARY": "AUXILIARY",
    "TR_V1": "TR_REGULAR",
    "TR_1": "TR_REGULAR",
    "TR_VERB": "TR_REGULAR",
    "TR_REGULAR": "TR_REGULAR",
    "LA_I": "LA_I",
    "LA_II": "LA_II",
    "LA_III": "LA_III",
    "LA_IV": "LA_IV",
    "RU_I": "RU_I",
    "RU_II": "RU_II",
    "CLASS_1": "CLASS_1",
    "CLASS_2": "CLASS_2",
    "FR_ER": "FR_ER",
    "FR_IR": "FR_IR",
    "FR_RE": "FR_RE",
    "ES_AR": "ES_AR",
    "ES_ER": "ES_ER",
    "ES_IR": "ES_IR",
    "PT_AR": "PT_AR",
    "PT_ER": "PT_ER",
    "PT_IR": "PT_IR",
    "IT_ARE": "IT_ARE",
    "IT_ERE": "IT_ERE",
    "IT_IRE": "IT_IRE",
}


def normalize_conjugation_class(
    raw: Any,
    lang: str = "DE",
    pos: str | None = "VERB",
) -> str | None:
    """Normalize conjugationClass values across languages; reject meaningless tokens."""
    if pos is not None and str(pos).strip().upper() != "VERB":
        return None
    if raw is None:
        return None
    s = re.sub(r"\s+", " ", str(raw)).strip()
    if not s:
        return None

    low = s.lower()
    if low in {"-", "—", "null", "none", "n/a", "undefined", "verb", "verbs"}:
        return None
    if re.fullmatch(r"\d+", s):
        return None

    code = (lang or "DE").strip().upper()

    # Check bare suffix endings like "-er", "-ar", "-are"
    if low == "-er":
        if code in {"ES", "PT"}:
            return f"{code}_ER"
        return "FR_ER"
    if low == "-ir" and code in {"FR", "ES", "PT"}:
        return f"{code}_IR"
    if low == "-re" and code == "FR":
        return "FR_RE"
    if low == "-ar" and code in {"ES", "PT"}:
        return f"{code}_AR"
    if low in {"-are", "-ere", "-ire"} and code == "IT":
        return f"IT_{low[1:].upper()}"

    key = re.sub(r"[\s-]+", "_", s.upper()).strip("_")

    if key in _CONJ_SIMPLE_MAP:
        return _CONJ_SIMPLE_MAP[key]

    # Language-scoped Roman numerals
    if code == "LA" and key in {"I", "II", "III", "IV"}:
        return f"LA_{key}"
    if code == "RU" and key in {"I", "II"}:
        return f"RU_{key}"

    return None


def clean_definitions(term_text: str, definitions: List[dict]) -> Tuple[List[dict], dict]:
    """Filter non-lexical / ordinal / self-echo definitions and normalize domains."""
    kept: List[dict] = []
    removed = 0
    seen = set()

    for d in definitions or []:
        if not isinstance(d, dict):
            continue
        meaning = re.sub(r"\s+", " ", (d.get("meaning") or "")).strip()
        if is_junk_meaning(meaning, term_text):
            removed += 1
            continue
        dom = normalize_domain(d.get("domain"), "GENERAL")
        key = (meaning.lower(), dom)
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        copy_d = dict(d)
        copy_d["meaning"] = meaning
        copy_d["domain"] = dom
        kept.append(copy_d)

    return kept, {"removed": removed}


def sanitize_article_and_gender(term_obj: dict, src_lang: str = "DE") -> dict:
    """Apply 12-language grammatical consistency rules to article/gender/partOfSpeech."""
    lang = (term_obj.get("lang") or src_lang or "DE").strip().upper()
    if lang not in VALID_LANGS:
        lang = "DE"
    rules = LANGUAGE_ARTICLE_RULES.get(lang, LANGUAGE_ARTICLE_RULES["DE"])

    pos = (term_obj.get("partOfSpeech") or "").strip().upper() or None
    if pos not in VALID_POS:
        pos = None

    art = (term_obj.get("article") or term_obj.pop("artikel", "") or "").strip().lower()
    if art in {"null", "none", "der/die/das/null", "n/a", "no article", "undefined", ""} or art in POS_GARBAGE_ARTICLES:
        art = ""

    gender = (term_obj.get("gender") or "").strip().upper()
    if gender not in VALID_GENDER:
        gender = ""

    if pos is not None and pos != "NOUN":
        art = ""
        gender = ""
    elif not rules["genders"]:
        art = ""
        gender = ""
    else:
        if gender and gender not in rules["genders"]:
            gender = ""
        if art and (not rules["articles"] or art not in rules["articles"]):
            art = ""
        if art and art in rules["a2g"]:
            gender = rules["a2g"][art]

    if "article" in term_obj or art:
        term_obj["article"] = art or None
    if "gender" in term_obj or gender:
        term_obj["gender"] = gender or None
    if pos:
        term_obj["partOfSpeech"] = pos
    return term_obj


_RE_CYRILLIC = re.compile(r"[\u0400-\u04FF]")
_RE_LATIN_LETTER = re.compile(r"[A-Za-zÄÖÜäöüßÇĞİÖŞÜçğıöşüÀ-ÿ]")
_RE_TURKISH_SPEC = re.compile(r"[ğĞşŞıİ]")
_RE_DE_ESZETT = re.compile(r"[ßẞ]")


def detect_language_anomaly(
    text: str,
    lang: str,
    article: str | None = None,
    definitions: List[dict] | None = None,
) -> List[str]:
    """Detect script/orthography/article/translation language mismatches for any of 12 Glossa languages."""
    issues: List[str] = []
    t = (text or "").strip()
    src = (lang or "").strip().upper()
    art = (article or "").strip().lower()

    has_cyr = bool(_RE_CYRILLIC.search(t))
    has_lat = bool(_RE_LATIN_LETTER.search(t))

    if has_cyr and src not in {"RU", "SR", "MK"}:
        issues.append("cyrillic_in_non_slavic")
    if src in {"RU", "MK"} and has_lat and not has_cyr:
        issues.append("missing_cyrillic_script")
    if _RE_TURKISH_SPEC.search(t) and src in {"DE", "EN", "FR", "ES", "IT", "PT", "LA"}:
        issues.append("turkish_chars_in_foreign_term")
    if _RE_DE_ESZETT.search(t) and src in {"TR", "EN", "FR", "ES", "IT", "PT", "RO", "LA"}:
        issues.append("german_eszett_in_non_de")

    if art:
        if src in {"TR", "EN"} and art not in {"null", "none"}:
            issues.append("article_on_genderless_lang")
        elif art in POS_GARBAGE_ARTICLES:
            issues.append("pos_garbage_in_article")
        elif src in LANGUAGE_ARTICLE_RULES:
            allowed_arts = LANGUAGE_ARTICLE_RULES[src]["articles"]
            if allowed_arts and art not in allowed_arts and art not in {"null", "none", ""}:
                issues.append("foreign_article_for_lang")

    for d in definitions or []:
        if not isinstance(d, dict):
            continue
        dlang = (d.get("language") or "").strip().upper()
        meaning = (d.get("meaning") or "").strip()
        if dlang and dlang == src and "same_src_tgt_lang" not in issues:
            issues.append("same_src_tgt_lang")
        if t and meaning and meaning.lower() == t.lower() and "self_echo_meaning" not in issues:
            issues.append("self_echo_meaning")

    return issues


def _clean_opt_str(val: Any, max_len: int = 120) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val)).strip()
    if not s or s.lower() in {"null", "none", "n/a", "undefined", "-"}:
        return None
    return s[:max_len]


def _validate_case_matrix(val: Any) -> List[dict] | None:
    if not isinstance(val, list) or not val:
        return None
    out: List[dict] = []
    for item in val:
        if not isinstance(item, dict):
            continue
        prep = _clean_opt_str(item.get("prep"), 64)
        case = _clean_opt_str(item.get("case"), 64)
        if prep and case:
            entry = dict(item)
            entry["prep"] = prep
            entry["case"] = case
            out.append(entry)
    return out or None


def _validate_semantic_relations(val: Any, src_lang: str = "DE") -> Dict[str, Any] | None:
    if not isinstance(val, dict) or not val:
        return None
    relation_keys = {"synonyms", "antonyms", "hypernyms", "hyponyms", "related"}
    out: Dict[str, Any] = {}
    flat_bucket: Dict[str, List[str]] = {}
    norm_src = str(src_lang or "DE").strip().upper()
    if norm_src not in VALID_LANGS:
        norm_src = "DE"

    for k, v in val.items():
        raw_k = str(k or "").strip()
        lk = raw_k.upper()
        lkey = raw_k.lower()
        # Flat format: {"synonyms": [...], "antonyms": [...], "hypernyms": [...], "hyponyms": [...]}
        if lkey in relation_keys and isinstance(v, list):
            items = [s for item in v if isinstance(item, str) and (s := item.strip())]
            if items:
                flat_bucket[lkey] = list(dict.fromkeys(items))[:24]
            continue
        if lk not in VALID_LANGS:
            continue
        if isinstance(v, list):
            cleaned_list = [s for item in v if isinstance(item, str) and (s := item.strip())]
            if cleaned_list:
                out[lk] = list(dict.fromkeys(cleaned_list))[:24]
        elif isinstance(v, dict):
            nested: Dict[str, List[str]] = {}
            for rk, rv in v.items():
                rkey = str(rk or "").strip().lower()
                if not rkey or not isinstance(rv, list):
                    continue
                items = [s for item in rv if isinstance(item, str) and (s := item.strip())]
                if items:
                    nested[rkey] = list(dict.fromkeys(items))[:24]
            if nested:
                out[lk] = nested

    if flat_bucket:
        existing_src = out.get(norm_src)
        if isinstance(existing_src, dict):
            for rk, items in flat_bucket.items():
                merged = list(dict.fromkeys([*(existing_src.get(rk) or []), *items]))[:24]
                existing_src[rk] = merged
        else:
            out[norm_src] = flat_bucket

    return out or None


def _validate_historical_forms(val: Any) -> List[Dict[str, str]] | None:
    if not isinstance(val, list) or not val:
        return None
    out: List[Dict[str, str]] = []
    for item in val:
        if not isinstance(item, dict):
            continue
        period = _clean_opt_str(item.get("period"), 100)
        form = _clean_opt_str(item.get("form"), 120)
        meaning = _clean_opt_str(item.get("meaning"), 400)
        if not (period and form and meaning):
            continue
        entry: Dict[str, str] = {"period": period, "form": form, "meaning": meaning}
        note = _clean_opt_str(item.get("note"), 500)
        source = _clean_opt_str(item.get("source"), 300)
        if note:
            entry["note"] = note
        if source:
            entry["source"] = source
        out.append(entry)
        if len(out) >= 15:
            break
    return out or None


def sanitize_grammar_fields(term_obj: dict, src_lang: str = "DE") -> dict:
    """Validate and normalize all 12-language Prisma Term & Definition grammar fields (v2)."""
    sanitize_article_and_gender(term_obj, src_lang=src_lang)
    lang = (term_obj.get("lang") or src_lang or "DE").strip().upper()
    if lang not in VALID_LANGS:
        lang = "DE"
    pos = term_obj.get("partOfSpeech")

    # Canonical lemma & headword
    head_text = _clean_opt_str(term_obj.get("text") or term_obj.get("term"), 180)
    term_obj["lemma"] = _clean_opt_str(term_obj.get("lemma"), 160) or head_text

    # Script Unicode consistency
    raw_script = str(term_obj.get("script") or "").strip().upper()
    if head_text:
        has_cyr = bool(_RE_CYRILLIC.search(head_text))
        has_lat = bool(_RE_LATIN_LETTER.search(head_text))
        if has_cyr and has_lat:
            raw_script = "LATIN_CYRILLIC"
        elif has_cyr:
            raw_script = "CYRILLIC"
        elif has_lat:
            raw_script = "LATIN"
    if raw_script not in VALID_SCRIPT:
        if lang in {"RU", "MK"}:
            raw_script = "CYRILLIC"
        elif lang == "SR":
            raw_script = "LATIN_CYRILLIC"
        else:
            raw_script = "LATIN"
    term_obj["script"] = raw_script

    translit = _clean_opt_str(term_obj.get("transliteration"), 180)
    term_obj["transliteration"] = translit if lang in {"RU", "SR", "MK"} else None

    # Slavic animacy (RU, SR nouns) and verb aspect (RU, SR, MK verbs)
    anim = str(term_obj.get("animacy") or "").strip().upper()
    if lang in {"RU", "SR"} and (pos in {None, "NOUN"}) and anim in VALID_ANIMACY:
        term_obj["animacy"] = anim
    else:
        term_obj["animacy"] = None

    aspect = str(term_obj.get("aspect") or "").strip().upper()
    if lang in {"RU", "SR", "MK"} and (pos in {None, "VERB"}) and aspect in VALID_ASPECT:
        term_obj["aspect"] = aspect
        term_obj["aspectPair"] = _clean_opt_str(term_obj.get("aspectPair"), 140)
    else:
        term_obj["aspect"] = None
        term_obj["aspectPair"] = None

    # Declension / conjugation / definiteForm / vowelHarmony
    decl_cls = _clean_opt_str(term_obj.get("declensionClass"), 64)
    term_obj["declensionClass"] = decl_cls if (lang in {"LA", "RU", "RO", "SR", "DE"} and pos in {None, "NOUN"}) else None

    term_obj["conjugationClass"] = normalize_conjugation_class(
        term_obj.get("conjugationClass"), lang=lang, pos=pos
    )

    def_form = _clean_opt_str(term_obj.get("definiteForm"), 120)
    term_obj["definiteForm"] = def_form if (lang in {"RO", "MK"} and pos in {None, "NOUN"}) else None

    vh = _clean_opt_str(term_obj.get("vowelHarmony"), 160)
    term_obj["vowelHarmony"] = vh if lang == "TR" else None

    # Auxiliary sanitization for verbs
    aux = _clean_opt_str(term_obj.get("auxiliary"), 32)
    if aux:
        aux_low = aux.lower()
        allowed_aux = {
            "DE": {"haben", "sein", "haben/sein"},
            "FR": {"avoir", "être", "avoir/être"},
            "IT": {"avere", "essere", "avere/essere"},
            "ES": {"haber"},
            "PT": {"ter", "haver"},
            "RO": {"avea", "fi"},
        }.get(lang, set())
        term_obj["auxiliary"] = aux_low if (pos in {None, "VERB"} and aux_low in allowed_aux) else None
    else:
        term_obj["auxiliary"] = None

    # Textual inflection / phonetics / optional editorial fields
    for fname, mlen in (
        ("plural", 120), ("genitive", 120), ("comparative", 120), ("superlative", 120),
        ("pastTense", 120), ("pastParticiple", 120), ("presentParticiple", 120),
        ("verbPrefix", 40), ("pronunciation", 160), ("syllables", 160),
        ("synonyms", 500), ("antonyms", 500), ("etymology", 2000),
    ):
        term_obj[fname] = _clean_opt_str(term_obj.get(fname), mlen)

    for bname in ("isRegular", "isSeparable", "isReflexive"):
        bval = term_obj.get(bname)
        term_obj[bname] = bval if isinstance(bval, bool) else None

    # Strict structured JSON field validation
    gp = term_obj.get("grammarProfile")
    term_obj["grammarProfile"] = gp if isinstance(gp, (dict, list)) and gp else None

    decl = term_obj.get("declension")
    term_obj["declension"] = decl if isinstance(decl, dict) and decl else None

    conj = term_obj.get("conjugation")
    term_obj["conjugation"] = conj if isinstance(conj, dict) and conj else None

    term_obj["caseMatrix"] = _validate_case_matrix(term_obj.get("caseMatrix"))
    term_obj["semanticRelations"] = _validate_semantic_relations(term_obj.get("semanticRelations"), src_lang=lang)
    term_obj["historicalForms"] = _validate_historical_forms(term_obj.get("historicalForms"))

    es = term_obj.get("etymologySources")
    term_obj["etymologySources"] = es if isinstance(es, list) and es else None

    # Strict cross-POS clearing
    if pos is not None and pos != "NOUN":
        term_obj["article"] = None
        term_obj["gender"] = None
        term_obj["plural"] = None
        term_obj["genitive"] = None
        term_obj["animacy"] = None
        term_obj["definiteForm"] = None
        term_obj["declensionClass"] = None

    if pos is not None and pos not in {"NOUN", "ADJECTIVE", "PRONOUN"}:
        term_obj["declension"] = None

    if pos is not None and pos != "VERB":
        term_obj["pastTense"] = None
        term_obj["pastParticiple"] = None
        term_obj["presentParticiple"] = None
        term_obj["auxiliary"] = None
        term_obj["conjugation"] = None
        term_obj["isRegular"] = None
        term_obj["isSeparable"] = None
        term_obj["isReflexive"] = None
        term_obj["verbPrefix"] = None
        term_obj["aspect"] = None
        term_obj["aspectPair"] = None
        term_obj["conjugationClass"] = None

    if pos is not None and pos not in {"ADJECTIVE", "ADVERB"}:
        term_obj["comparative"] = None
        term_obj["superlative"] = None

    # isSeparable <-> verbPrefix consistency (when verb)
    if pos in {None, "VERB"}:
        if term_obj["isSeparable"] is False:
            term_obj["verbPrefix"] = None
        elif term_obj["verbPrefix"]:
            term_obj["isSeparable"] = True

    # Level, domain, secondaryDomains, contextTags
    lvl = str(term_obj.get("level") or "UNKNOWN").strip().upper()
    term_obj["level"] = lvl if lvl in VALID_LEVEL else "UNKNOWN"

    pdom = normalize_domain(term_obj.get("primaryDomain"), "GENERAL")
    term_obj["primaryDomain"] = pdom

    sec_out: List[str] = []
    for sd in term_obj.get("secondaryDomains") or []:
        nd = normalize_domain(sd, "")
        if nd and nd != pdom and nd not in sec_out:
            sec_out.append(nd)
        if len(sec_out) >= 4:
            break
    term_obj["secondaryDomains"] = sec_out

    tags_out: List[str] = []
    for tag in term_obj.get("contextTags") or []:
        ts = re.sub(r"\s+", " ", str(tag)).strip().lower()[:48]
        if ts and ts not in tags_out:
            tags_out.append(ts)
        if len(tags_out) >= 6:
            break
    term_obj["contextTags"] = tags_out

    # Normalize definition registers if definitions list present
    if isinstance(term_obj.get("definitions"), list):
        for d in term_obj["definitions"]:
            if isinstance(d, dict):
                reg = str(d.get("register") or "NEUTRAL").strip().upper()
                d["register"] = reg if reg in VALID_REGISTER else "NEUTRAL"
                d["domain"] = normalize_domain(d.get("domain"), pdom)

    return term_obj
