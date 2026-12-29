"""Three transcript views, from strictest to most lenient.

raw         annotation marks removed, case and punctuation kept
normalized  Whisper's multilingual basic normalizer
filtered    normalized, minus stop words, one-letter tokens and fillers
"""
import re
from functools import lru_cache

from transformers.models.whisper.english_normalizer import BasicTextNormalizer

VIEWS = ("raw", "normalized", "filtered")

# Hesitation sounds. Add the spellings your own annotation guide uses.
FILLED_PAUSES = frozenset({"euh", "heu", "hum", "humm", "hmm", "mh", "mmh"})
# Fillers named in the 2025 paper. It removed 11 but printed only these six.
FILLERS = frozenset({"euh", "bah", "humm", "oui", "ok", "non"})

_basic = BasicTextNormalizer()


@lru_cache(maxsize=1)
def _stop_words():
    from spacy.lang.fr.stop_words import STOP_WORDS

    # Split "aujourd'hui" and similar the way the normalizer does.
    return frozenset(token for word in STOP_WORDS for token in _basic(word).split())


def raw(text):
    return re.sub(r"\s+", " ", re.sub(r"[#\[\]]", " ", text)).strip()


def normalized(text):
    return _basic(raw(text)).strip()


def filtered(text):
    dropped = _stop_words() | FILLERS
    return " ".join(t for t in normalized(text).split() if len(t) > 1 and t not in dropped)


def apply(text, view):
    return {"raw": raw, "normalized": normalized, "filtered": filtered}[view](text)
