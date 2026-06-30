"""
word_completer.py
=================
Ultra-lightweight OCR word completion module.
Supports English AND Arabic signage vocabulary.
No GPU needed. No large models. ~10 MB RAM total.

Dependencies:
    pip install symspellpy

Usage:
    from word_completer import WordCompleter
    completer = WordCompleter()
    result = completer.complete("pharma")     # → "pharmacy"
    result = completer.complete("صيدل")       # → "صيدلية"
"""

import re
import os
import urllib.request
from collections import deque
from pathlib import Path

# ── Optional: symspellpy for English frequency-ranked lookup ─────────────────
try:
    from symspellpy import SymSpell, Verbosity
    _SYMSPELL_AVAILABLE = True
except ImportError:
    _SYMSPELL_AVAILABLE = False
    print("[WordCompleter] symspellpy not found — using built-in Trie only.")
    print("                Install with:  pip install symspellpy")


# ─────────────────────────────────────────────────────────────────────────────
# TRIE  (pure Python, zero dependencies, handles Arabic Unicode fine)
# ─────────────────────────────────────────────────────────────────────────────

class TrieNode:
    __slots__ = ("children", "freq", "word")

    def __init__(self):
        self.children: dict[str, "TrieNode"] = {}
        self.freq: int = 0
        self.word: str | None = None


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word: str, freq: int = 1) -> None:
        node = self.root
        for ch in word:          # do NOT lowercase Arabic — it has no case
            node = node.children.setdefault(ch, TrieNode())
        node.word = word
        node.freq = freq

    def completions(self, prefix: str, top_k: int = 5) -> list[tuple[str, int]]:
        node = self.root
        for ch in prefix:
            if ch not in node.children:
                return []
            node = node.children[ch]
        results: list[tuple[str, int]] = []
        self._dfs(node, results, top_k)
        results.sort(key=lambda x: -x[1])
        return results[:top_k]

    def _dfs(self, node: TrieNode, out: list, top_k: int) -> None:
        if len(out) >= top_k * 3:
            return
        if node.word:
            out.append((node.word, node.freq))
        for child in node.children.values():
            self._dfs(child, out, top_k)


# ─────────────────────────────────────────────────────────────────────────────
# ENGLISH SIGNAGE WORDS
# ─────────────────────────────────────────────────────────────────────────────

_EN_WORDS: list[tuple[str, int]] = [
    ("entrance", 9000), ("exit", 9500), ("emergency", 8500), ("elevator", 8000),
    ("escalator", 7500), ("reception", 8200), ("information", 8800), ("security", 8600),
    ("bathroom", 8400), ("restroom", 8300), ("parking", 8700), ("hospital", 9100),
    ("pharmacy", 9200), ("pharmacist", 7000), ("pharmaceutical", 6000),
    ("restaurant", 9000), ("supermarket", 8500), ("market", 9000), ("shop", 9200),
    ("store", 9100), ("mall", 8800), ("center", 9300), ("centre", 9000),
    ("street", 9400), ("avenue", 8600), ("boulevard", 7800), ("road", 9500),
    ("highway", 8700), ("station", 9000), ("airport", 8800), ("terminal", 8500),
    ("hotel", 9100), ("school", 9200), ("university", 8900), ("college", 8700),
    ("library", 8800), ("museum", 8600), ("clinic", 8500), ("police", 9000),
    ("fire", 9300), ("ambulance", 8800), ("danger", 9000), ("warning", 9100),
    ("caution", 8700), ("stop", 9500), ("open", 9500), ("closed", 9200),
    ("welcome", 9100), ("private", 8900), ("public", 9000), ("free", 9400),
    ("sale", 9300), ("discount", 8800), ("offer", 8900), ("price", 9100),
    ("expiry", 8000), ("expired", 7800), ("ingredients", 8200), ("nutrition", 8100),
    ("calories", 8000), ("protein", 7900), ("sodium", 7700), ("sugar", 8500),
    ("organic", 8300), ("natural", 8600), ("fresh", 8800), ("frozen", 8400),
    ("refrigerate", 7500), ("allergen", 7200), ("contains", 8800), ("directions", 8000),
    ("telephone", 8500), ("television", 8300), ("temperature", 8400),
    ("department", 8600), ("management", 8400), ("administration", 8000),
    ("international", 8500), ("national", 8800), ("government", 8700),
    ("company", 9000), ("corporation", 8500), ("limited", 8800), ("group", 9000),
]

# ─────────────────────────────────────────────────────────────────────────────
# ARABIC SIGNAGE WORDS
# Common words found on Egyptian / Arab-world signs, labels, and banners.
# ─────────────────────────────────────────────────────────────────────────────

_AR_WORDS: list[tuple[str, int]] = [
    # Navigation / directions
    ("مدخل",    9500),   # entrance
    ("مخرج",    9500),   # exit
    ("طوارئ",   9000),   # emergency
    ("مصعد",    8500),   # elevator
    ("سلم",     8000),   # stairs
    ("استقبال", 8800),   # reception
    ("معلومات", 8700),   # information
    ("امن",     8600),   # security
    ("حراسة",   8200),   # guard
    ("حمام",    8800),   # bathroom
    ("دورة المياه", 8500),
    ("موقف",    8700),   # parking
    ("انتظار",  8400),   # waiting
    ("وقوف",    8600),   # stopping/parking
    ("ممنوع الوقوف", 8300),
    ("اتجاه",   8500),   # direction
    ("شمال",    8200),   # north
    ("جنوب",    8200),   # south
    ("شرق",     8200),   # east
    ("غرب",     8200),   # west
    ("يمين",    8600),   # right
    ("يسار",    8600),   # left
    ("امام",    8400),   # ahead
    ("خلف",     8000),   # behind
    ("الطابق",  8500),   # floor/level
    ("الدور",   8300),   # floor/level (alt)

    # Healthcare
    ("مستشفى",  9200),   # hospital
    ("صيدلية",  9300),   # pharmacy
    ("صيدلاني", 7500),   # pharmacist
    ("عيادة",   8800),   # clinic
    ("مركز صحي", 8500),
    ("طوارئ طبية", 8200),
    ("دكتور",   8500),   # doctor
    ("طبيب",    8700),   # doctor (formal)
    ("ممرضة",   7800),   # nurse
    ("مختبر",   7500),   # laboratory
    ("اشعة",    7800),   # radiology
    ("جراحة",   7500),   # surgery

    # Commerce / retail
    ("سوبرماركت", 8500),
    ("بقالة",   8800),   # grocery
    ("سوق",     9000),   # market
    ("محل",     9000),   # shop
    ("مول",     8800),   # mall
    ("مركز تجاري", 8500),
    ("مطعم",    9200),   # restaurant
    ("كافيه",   8500),   # café
    ("مخبز",    8300),   # bakery
    ("فندق",    9000),   # hotel
    ("شقق",     8200),   # apartments

    # Public services
    ("مدرسة",   9000),   # school
    ("جامعة",   8800),   # university
    ("كلية",    8500),   # college
    ("مكتبة",   8500),   # library
    ("متحف",    8300),   # museum
    ("شرطة",    9000),   # police
    ("نار",     8500),   # fire
    ("اسعاف",   8800),   # ambulance
    ("مطافئ",   8200),   # fire brigade
    ("بنك",     9000),   # bank
    ("صراف",    8500),   # ATM/cashier
    ("بريد",    8500),   # post office
    ("محطة",    9000),   # station
    ("مطار",    9000),   # airport
    ("ميناء",   8200),   # port

    # Signs / labels
    ("خطر",     9200),   # danger
    ("تحذير",   9000),   # warning
    ("احذر",    8800),   # caution
    ("ممنوع",   9300),   # forbidden
    ("مسموح",   8500),   # allowed
    ("توقف",    9000),   # stop
    ("مفتوح",   9200),   # open
    ("مغلق",    9200),   # closed
    ("اهلا",    8500),   # welcome
    ("مرحبا",   8500),   # welcome (alt)
    ("خاص",     8800),   # private
    ("عام",     8600),   # public
    ("مجاني",   8700),   # free
    ("للبيع",   8800),   # for sale
    ("تخفيض",   8500),   # discount
    ("عرض",     8700),   # offer
    ("سعر",     8800),   # price
    ("الاسعار", 8300),   # prices

    # Product labels
    ("تاريخ الانتهاء", 8500),
    ("منتهي الصلاحية", 8000),
    ("مكونات",  8200),   # ingredients
    ("قيمة غذائية", 8000),
    ("سعرات",   7800),   # calories
    ("بروتين",  7700),   # protein
    ("سكر",     8500),   # sugar
    ("عضوي",    8000),   # organic
    ("طبيعي",   8500),   # natural
    ("طازج",    8700),   # fresh
    ("مجمد",    8200),   # frozen
    ("يحتوي على", 8500), # contains
    ("طريقة الاستخدام", 7800),
]


# ─────────────────────────────────────────────────────────────────────────────
# CONTEXT WINDOW
# ─────────────────────────────────────────────────────────────────────────────

class ContextWindow:
    _COOCCUR: dict[str, dict[str, float]] = {
        # English
        "hospital":  {"pharmacy": 1.4, "clinic": 1.3, "emergency": 1.5, "reception": 1.2},
        "emergency": {"exit": 1.5, "entrance": 1.3, "department": 1.4},
        "parking":   {"entrance": 1.3, "exit": 1.4, "elevator": 1.2},
        "fire":      {"exit": 1.8, "emergency": 1.4},
        "sale":      {"discount": 1.5, "offer": 1.4, "price": 1.3},
        # Arabic
        "مستشفى":   {"صيدلية": 1.4, "عيادة": 1.3, "طوارئ": 1.5, "استقبال": 1.2},
        "طوارئ":    {"مخرج": 1.5, "مدخل": 1.3},
        "موقف":     {"مدخل": 1.3, "مخرج": 1.4, "مصعد": 1.2},
        "مطعم":     {"مفتوح": 1.3, "مغلق": 1.3},
        "نار":      {"مخرج": 1.8, "طوارئ": 1.4},
        "تخفيض":    {"عرض": 1.5, "سعر": 1.3},
        "صيدلية":   {"دكتور": 1.3, "طبيب": 1.2, "مستشفى": 1.2},
    }

    def __init__(self, maxlen: int = 3):
        self._buf: deque[str] = deque(maxlen=maxlen)

    def push(self, word: str) -> None:
        if word:
            self._buf.append(word)

    def boost_for(self, candidate: str) -> float:
        boost = 1.0
        for ctx_word in self._buf:
            boost *= self._COOCCUR.get(ctx_word, {}).get(candidate, 1.0)
        return boost

    def clear(self) -> None:
        self._buf.clear()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _is_arabic(text: str) -> bool:
    arabic = sum(1 for ch in text if '\u0600' <= ch <= '\u06FF')
    total  = sum(1 for ch in text if ch.isalpha())
    return total > 0 and arabic / total > 0.5


_DIACRITICS = re.compile(r'[\u064B-\u065F\u0670]')

def _strip_diacritics(text: str) -> str:
    """Remove Arabic tashkeel so 'صَيدَلية' matches 'صيدلية' in the Trie."""
    return _DIACRITICS.sub('', text)


# ─────────────────────────────────────────────────────────────────────────────
# SYMSPELL DICTIONARY (English only)
# ─────────────────────────────────────────────────────────────────────────────

_FREQ_DICT_URL = (
    "https://raw.githubusercontent.com/mammothb/symspellpy/master/"
    "symspellpy/frequency_dictionary_en_82_765.txt"
)
_FREQ_DICT_PATH = Path(__file__).parent / "freq_dict_en.txt"


def _ensure_freq_dict() -> Path | None:
    if _FREQ_DICT_PATH.exists():
        return _FREQ_DICT_PATH
    print("[WordCompleter] Downloading English frequency dictionary (~2 MB, once only)...")
    try:
        urllib.request.urlretrieve(_FREQ_DICT_URL, _FREQ_DICT_PATH)
        print(f"[WordCompleter] Saved to {_FREQ_DICT_PATH}")
        return _FREQ_DICT_PATH
    except Exception as e:
        print(f"[WordCompleter] Download failed: {e}  — falling back to Trie only.")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLASS
# ─────────────────────────────────────────────────────────────────────────────

class WordCompleter:
    """
    Lightweight word-completion for partial OCR output.
    Handles English and Arabic independently using separate Tries.
    """

    def __init__(
        self,
        min_prefix_len: int = 2,
        min_confidence: float = 0.75,
        context_window: int = 3,
        use_symspell: bool = True,
    ):
        self.min_prefix_len = min_prefix_len
        self.min_confidence = min_confidence
        self._ctx = ContextWindow(maxlen=context_window)

        # English Trie
        self._trie_en = Trie()
        for word, freq in _EN_WORDS:
            self._trie_en.insert(word.lower(), freq)

        # Arabic Trie
        self._trie_ar = Trie()
        for word, freq in _AR_WORDS:
            self._trie_ar.insert(_strip_diacritics(word), freq)

        # SymSpell (English only)
        self._sym = None
        if use_symspell and _SYMSPELL_AVAILABLE:
            self._sym = SymSpell(max_dictionary_edit_distance=0, prefix_length=7)
            dict_path = _ensure_freq_dict()
            if dict_path:
                self._sym.load_dictionary(str(dict_path), term_index=0, count_index=1)
                for word, freq in _EN_WORDS:
                    self._sym.create_dictionary_entry(word.lower(), freq)
                print("[WordCompleter] SymSpell (EN) ready.")
            else:
                self._sym = None

        backend = "SymSpell+Trie(EN) + Trie(AR)" if self._sym else "Trie(EN) + Trie(AR)"
        print(f"[WordCompleter] Initialised.  Backend: {backend}")

    # ── Public API ───────────────────────────────────────────────────────────

    def complete(self, token: str, confidence: float = 0.0) -> str:
        token = token.strip()
        if not token:
            return token

        arabic = _is_arabic(token)
        # Normalise for lookup
        lookup = _strip_diacritics(token) if arabic else token.lower()

        # Trust high-confidence complete words
        if confidence >= self.min_confidence and self._is_known(lookup, arabic):
            self._ctx.push(token)
            return token

        if len(token) < self.min_prefix_len:
            return token

        candidates = self._get_candidates(lookup, arabic)
        if not candidates:
            return token

        best = max(candidates, key=lambda item: item[1] * self._ctx.boost_for(item[0]))
        completed = best[0]
        self._ctx.push(completed)
        return completed

    def complete_ocr_result(self, ocr_results: list[tuple]) -> list[tuple]:
        """
        Input:  [(box, text, score), ...]
        Output: [(box, completed_text, score), ...]
        """
        out = []
        for box, text, score in ocr_results:
            words = text.split()
            completed = [self.complete(w, score) for w in words]
            out.append((box, " ".join(completed), score))
        return out

    def push_context(self, word: str) -> None:
        self._ctx.push(word)

    def reset_context(self) -> None:
        self._ctx.clear()

    # ── Private ──────────────────────────────────────────────────────────────

    def _is_known(self, token: str, arabic: bool) -> bool:
        trie = self._trie_ar if arabic else self._trie_en
        node = trie.root
        for ch in token:
            if ch not in node.children:
                return False
            node = node.children[ch]
        return node.word is not None

    def _get_candidates(self, prefix: str, arabic: bool) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        if arabic:
            for word, freq in self._trie_ar.completions(prefix, top_k=10):
                scores[word] = float(freq)
        else:
            if self._sym:
                try:
                    for r in self._sym.lookup(prefix, Verbosity.ALL, max_edit_distance=0):
                        if r.term.startswith(prefix):
                            scores[r.term] = float(r.count)
                except Exception:
                    pass
            for word, freq in self._trie_en.completions(prefix, top_k=10):
                scores[word] = scores.get(word, 0) + float(freq)
        return list(scores.items())


# ─────────────────────────────────────────────────────────────────────────────
# STANDALONE TEST
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n── English completion ──\n")
    wc = WordCompleter(use_symspell=True)

    for token, conf in [("pharma", 0.40), ("entr", 0.35), ("hosp", 0.30),
                         ("exit", 0.90), ("restaur", 0.45), ("disc", 0.38)]:
        result = wc.complete(token, conf)
        print(f"  {token!r:14s} (conf={conf:.2f})  {'kept' if result == token else '→ '+result}")

    print("\n── Arabic completion ──\n")
    for token, conf in [("صيدل", 0.35), ("مستش", 0.30), ("مخر", 0.40),
                         ("مدخ", 0.40), ("طوار", 0.35), ("تخف", 0.38),
                         ("مطع", 0.42), ("مفتو", 0.45), ("مغل", 0.40),
                         ("مخرج", 0.92)]:
        result = wc.complete(token, conf)
        print(f"  {token!r:12s} (conf={conf:.2f})  {'kept' if result == token else '→ '+result}")

    print("\n── Arabic context re-ranking ──\n")
    wc2 = WordCompleter(use_symspell=False)
    wc2.push_context("مستشفى")
    r = wc2.complete("صيدل", 0.30)
    print(f"  After 'مستشفى':  'صيدل' → {r!r}  (expected 'صيدلية')")
    wc2.push_context("نار")
    r = wc2.complete("مخر", 0.30)
    print(f"  After 'نار':     'مخر'  → {r!r}  (expected 'مخرج')")