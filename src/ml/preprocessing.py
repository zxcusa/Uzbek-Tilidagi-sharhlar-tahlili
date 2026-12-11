"""Uzbek text preprocessing (Latin & Cyrillic), negation binding, and aspect extraction."""

from __future__ import annotations

import re
from typing import List

# Minimal Uzbek stopwords; intentionally excludes sentiment-bearing negations/conjunctions
# such as "emas", "yo'q", "lekin", "biroq", "ammo", "juda", "hech".
UZBEK_STOPWORDS = frozenset(
    {
        "va",
        "ham",
        "bu",
        "shu",
        "o'sha",
        "bilan",
        "uchun",
        "kabi",
        "edi",
        "ekan",
        "esa",
        "deb",
        "bir",
        "har",
        "kim",
        "nima",
        "qayerda",
        "men",
        "sen",
        "biz",
        "siz",
        "ular",
        "uning",
        "bizning",
        "mening",
        "sizning",
        "bo'yicha",
        "orqali",
        "boshqa",
        "yana",
        "hali",
        "doim",
    }
)

CYRILLIC_TO_LATIN: dict[str, str] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo",
    "ж": "j", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "x", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'",
    "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya", "ў": "o'", "қ": "q",
    "ғ": "g'", "ҳ": "h",
}

APOSTROPHE_RE = re.compile(r"[‘’ʼ`´]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
NON_WORD_RE = re.compile(r"[^a-z0-9'\s]")
MULTI_SPACE_RE = re.compile(r"\s+")
NEGATION_RE = re.compile(r"\b([a-z0-9']+)\s+(emas|yo'q)\b")

ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Taom va ichimlik": (
        "ovqat", "taom", "osh", "shashlik", "lavash", "kabob", "manti",
        "somsa", "mazali", "bemaza", "pish", "salat", "kofe", "choy",
        "non", "desert", "shirin", "porsiya", "sous", "go'sht", "tovuq",
        "sho'r", "burger", "pits", "ta'm", "mazasi",
    ),
    "Xizmat va muomala": (
        "ofitsiant", "xizmat", "sotuvchi", "xodim", "administrator", "muomala",
        "muloyim", "qo'pol", "qopol", "tabassum", "maslahat", "e'tibor",
        "hurmat", "qorovul", "kassir", "menejer", "servis",
    ),
    "Narx va kassa": (
        "narx", "qimmat", "arzon", "hamyonbop", "chegirma", "aksiya",
        "skidka", "hisob", "kassa", "chek", "bo'lib to'lash", "aldab",
        "aldash", "pul", "to'lov",
    ),
    "Tezlik va yetkazib berish": (
        "tez", "sekin", "kech", "navbat", "daqiqa", "soat", "yetkazib",
        "yetkazish", "dostavka", "kuryer", "kutdik", "kutib", "kutish",
        "chaqqon", "tayyor", "vaqt",
    ),
    "Tozalik va muhit": (
        "toza", "kir", "ozoda", "shinam", "interyer", "hid", "gigiyena",
        "tartib", "konditsioner", "musiqa", "avtoturargoh", "pollar",
        "joy", "havo", "sharoit",
    ),
    "Mahsulot sifati": (
        "mahsulot", "tovar", "yangi", "muddat", "sifat", "chiriy", "chirigan",
        "eski", "mato", "texnika", "kafolat", "assortiment", "o'lcham",
        "qadoqlash", "kolleksiya", "brak",
    ),
}


def cyrillic_to_latin(text: str) -> str:
    """Transliterate Uzbek Cyrillic characters to Latin script."""
    out = []
    for ch in text:
        out.append(CYRILLIC_TO_LATIN.get(ch, ch))
    return "".join(out)


def normalize_uzbek_text(text: str) -> str:
    """Normalize Uzbek Latin/Cyrillic text, preserving apostrophes and binding negations."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().strip()
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = cyrillic_to_latin(cleaned)
    cleaned = APOSTROPHE_RE.sub("'", cleaned)
    cleaned = NON_WORD_RE.sub(" ", cleaned)
    # Remove standalone apostrophes not attached to letters
    cleaned = re.sub(r"(?<!\w)'|'(?!\w)", " ", cleaned)
    cleaned = MULTI_SPACE_RE.sub(" ", cleaned).strip()

    tokens = [tok for tok in cleaned.split() if tok not in UZBEK_STOPWORDS]
    joined = " ".join(tokens)
    # Bind Uzbek negation markers ("yaxshi emas" -> "yaxshi_emas") so unigrams capture polarity flip
    joined = NEGATION_RE.sub(r"\1_\2", joined)
    return joined


def extract_business_aspects(text: str) -> List[str]:
    """Identify business aspects mentioned in an Uzbek review (Latin or Cyrillic)."""
    normalized = cyrillic_to_latin((text or "").lower())
    normalized = APOSTROPHE_RE.sub("'", normalized)
    matched: List[str] = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(kw in normalized for kw in keywords):
            matched.append(aspect)
    return matched or ["Umumiy taassurot"]
