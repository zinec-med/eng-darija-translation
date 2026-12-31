"""Best-practice text normalization, language/script detection, intelligent acronym &
non-translatable entity protection, and sentence segmentation for Moroccan Darija <-> English (US).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Tuple

# Arabic diacritics (tashkeel) and tatweel
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL_RE = re.compile(r"\u0640+")
_ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060\uFEFF]")
_WHITESPACE_RE = re.compile(r"[ \t]+")
_ELONGATION_AR_RE = re.compile(r"([\u0621-\u064A\u0671-\u06D3])\1{2,}")
_ELONGATION_LAT_RE = re.compile(r"([a-zA-Z])\1{3,}")

# Character unification map (Persian/Urdu variants -> standard Arabic, keep Moroccan گ/پ/ڤ)
_CHAR_MAP = str.maketrans({
    "\u06A9": "\u0643",  # ک -> ك
    "\u06CC": "\u064A",  # ی -> ي
    "\u06C1": "\u0647",  # ہ -> ه
    "\u06D5": "\u0647",  # ە -> ه
    "\u2018": "'",
    "\u2019": "'",
    "\u201C": '"',
    "\u201D": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00A0": " ",
})

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHAR_RE = re.compile(r"[a-zA-Z]")

# Common Moroccan Darija Arabizi lexemes and digit-letter patterns
_ARABIZI_WORD_RE = re.compile(
    r"\b(?:salam|labas|bghit|bghina|dyal|dyali|dyalk|kifach|kidayr|kidayra|mzyan|mzyana|"
    r"bzaf|bezzaf|chokran|shokran|wach|wash|chno|shno|fin|fink|imta|3lach|3la|3lik|3ndi|"
    r"7it|7ta|7na|9bel|9rib|5oya|khouya|khti|daba|ghda|lbar7|lyoum|machi|mashi|walakin|"
    r"wakha|yallah|inchaallah|inchallah|hamdolillah|safi|zwina|zwin|khdam|khedma|dar|"
    r"flous|makaynch|kayn|kayna|homa|nta|nti|ana|hna|ntoma|galt|gal|goli|gouli|"
    r"sm7li|sem7li|afak|3afak|marhba|merhba|bslama|beslama|sbah|sba7|lkhir|msa)\b",
    re.IGNORECASE,
)
_ARABIZI_DIGIT_LETTER_RE = re.compile(r"(?:[a-zA-Z][235789][a-zA-Z]|[235789][a-zA-Z]{2,}|[a-zA-Z]{2,}[235789])")

# Common English words that must NOT be mistaken for acronyms when capitalized
_COMMON_UPPER_STOPWORDS = frozenset({
    "A", "I", "AM", "AN", "AS", "AT", "BE", "BY", "DO", "GO", "HE", "HI", "IF", "IN", "IS", "IT",
    "ME", "MY", "NO", "OF", "OH", "OK", "ON", "OR", "PM", "SO", "TO", "UP", "US", "WE",
    "ALL", "AND", "ANY", "ARE", "BAD", "BIG", "BUT", "CAN", "DAY", "DID", "END", "FAR", "FOR",
    "GET", "GOT", "HAD", "HAS", "HER", "HIM", "HIS", "HOW", "LET", "MAN", "MAY", "NEW", "NOT",
    "NOW", "OFF", "OLD", "ONE", "OUR", "OUT", "OWN", "PAY", "PUT", "RUN", "SAW", "SAY", "SEE",
    "SHE", "THE", "TOO", "TOP", "TRY", "TWO", "USE", "WAS", "WAY", "WHO", "WHY", "WIN", "YES",
    "YET", "YOU", "BACK", "BEEN", "BEST", "BOTH", "CALL", "CAME", "COME", "DOES", "DONE", "DOWN",
    "EACH", "EVEN", "EVER", "FIND", "FINE", "FROM", "GIVE", "GOOD", "HAVE", "HERE", "HELP",
    "HOME", "INTO", "JUST", "KEEP", "KNOW", "LAST", "LEFT", "LIFE", "LIKE", "LINE", "LONG",
    "LOOK", "LOVE", "MADE", "MAKE", "MANY", "MORE", "MOST", "MUCH", "MUST", "NAME", "NEED",
    "NEXT", "NICE", "ONLY", "OPEN", "OVER", "PART", "PLAY", "REAL", "SAID", "SAME", "SHOW",
    "SOME", "STOP", "SURE", "TAKE", "TALK", "TELL", "THAN", "THAT", "THEM", "THEN", "THEY",
    "THIS", "TIME", "TOLD", "VERY", "WAIT", "WANT", "WEEK", "WELL", "WENT", "WERE", "WHAT",
    "WHEN", "WILL", "WITH", "WORK", "YEAR", "YOUR",
})

# High-value tech brands, platforms, and Moroccan institutions kept verbatim
_KNOWN_BRANDS_RE = re.compile(
    r"\b(?:"
    r"WhatsApp|YouTube|GitHub|GitLab|ChatGPT|OpenAI|Anthropic|Gemini|Claude|"
    r"Instagram|TikTok|LinkedIn|Facebook|Telegram|Discord|Snapchat|Pinterest|Reddit|Slack|Zoom|"
    r"Google|Apple|Microsoft|Amazon|Netflix|Spotify|PayPal|Stripe|MasterCard|Visa|Airbnb|Uber|"
    r"PyTorch|TensorFlow|FastAPI|Next\.?js|React\.?js|Node\.?js|Vue\.?js|TypeScript|JavaScript|"
    r"Docker|Kubernetes|PostgreSQL|MongoDB|MySQL|Redis|Firebase|Cloudflare|CTranslate2|HuggingFace|"
    r"iPhone|iPad|iOS|macOS|Android|Windows|Linux|Ubuntu|Wi-?Fi|Bluetooth|"
    r"Jumia|Glovo|Inwi|Maroc Telecom|Attijariwafa|Bank Al-Maghrib|CIH|BMCE|BMCI|CFG|"
    r"ONCF|CNSS|CNOPS|ANAPEC|OCP|RAM|CDG|Lydec|Redal|Amendis|CTM|Supratours"
    r")\b"
)

# Priority-ordered regexes for non-translatable spans
_PROTECT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    # 1. Inline code backticks
    ("code", re.compile(r"`[^`\n]{1,120}`")),
    # 2. URLs, emails, and bare domains (e.g. atlasia.ma, github.com)
    ("url", re.compile(r"https?://\S+|www\.\S+|[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")),
    ("domain", re.compile(r"\b[a-zA-Z0-9-]{2,}\.(?:com|org|net|io|ai|ma|fr|gov|edu|dev|app|co)\b(?:/\S*)?", re.IGNORECASE)),
    # 3. Social handles & hashtags
    ("handle", re.compile(r"(?:^|(?<=\s))[@#][a-zA-Z0-9_]{2,40}\b")),
    # 4. File paths & filenames with extensions
    ("file", re.compile(r"(?:(?:/[a-zA-Z0-9._-]+){2,}|\b[a-zA-Z0-9_-]{2,}\.(?:pdf|csv|json|jsonl|parquet|py|js|ts|tsx|html|css|zip|tar|gz|png|jpg|jpeg|mp4|mp3|bin|onnx|gguf|txt|md|docx|xlsx)\b)", re.IGNORECASE)),
    # 5. Phone numbers (+212..., 06..., 05...) & IBAN/RIB & order/tracking IDs
    ("phone", re.compile(r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?){2,4}\d{2,4}")),
    ("code_id", re.compile(r"\b(?:[A-Z]{2,5}[-_]\d{2,}[A-Z0-9_-]*|[A-Z]{2}\d{2}[A-Z0-9]{10,26}|v\d+\.\d+(?:\.\d+)?)\b")),
    # 6. Model/tech alphanumeric tokens (e.g. RTX 4090, GPT-4o, COVID-19, 5G, 4G, 2FA, PEP8, UTF-8)
    ("alnum_tech", re.compile(r"\b(?:(?:RTX|GTX|GPT|Llama|Qwen|Gemma|BERT|T5|CPU|GPU|USB|HTTP|UTF|ISO|PEP|COVID|MP|H)[-\s]?\d+[a-zA-Z0-9.]*|\d+[GMK]?B|\d+G|2FA|3D|4K|8K)\b")),
    # 7. Programming identifiers (snake_case & camelCase)
    ("ident", re.compile(r"\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][a-zA-Z0-9]*)\b")),
    # 8. Known brands & Moroccan institutions
    ("brand", _KNOWN_BRANDS_RE),
]

# Standalone ALL-CAPS acronyms (2-8 uppercase letters + optional plural 's' or digits)
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,8}(?:[0-9]{0,2}|s)?\b")

# Embedded Latin proper/tech spans inside Arabic-script Darija (e.g., "GO HOLIDAYS", "pep8", "TensorRT")
_EMBEDDED_LATIN_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_.-]{1,30}(?:\s+[A-Z][A-Z0-9_.-]{1,20})*\b")

# Sentence boundary splitter preserving punctuation
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")


def normalize_common(text: str) -> str:
    """Normalize unicode, whitespace, quotes, and invisible characters."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = text.translate(_CHAR_MAP)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_darija(text: str, strip_diacritics: bool = True, collapse_elongations: bool = True) -> str:
    """Normalize Moroccan Darija text (Arabic script or Arabizi) for NMT."""
    text = normalize_common(text)
    if not text:
        return ""
    text = _TATWEEL_RE.sub("", text)
    if strip_diacritics:
        text = _ARABIC_DIACRITICS_RE.sub("", text)
    if collapse_elongations:
        text = _ELONGATION_AR_RE.sub(r"\1\1", text)
        text = _ELONGATION_LAT_RE.sub(r"\1\1\1", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def normalize_english(text: str) -> str:
    """Normalize US English text for NMT."""
    text = normalize_common(text)
    if not text:
        return ""
    text = _ELONGATION_LAT_RE.sub(r"\1\1\1", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def detect_language(text: str) -> str:
    """Detect whether input text is Moroccan Darija ('ary') or English ('en').

    Handles Arabic-script Darija (even with embedded English/French acronyms & brands)
    and Latin-script Arabizi.
    """
    if not text or not text.strip():
        return "en"
    ar_count = len(_ARABIC_CHAR_RE.findall(text))
    lat_count = len(_LATIN_CHAR_RE.findall(text))

    # Arabic script dominant (or substantial Arabic with embedded Latin acronyms/brands)
    if ar_count >= 3 and ar_count >= lat_count * 0.25:
        return "ary"
    if ar_count > 0 and ar_count >= lat_count * 0.35:
        return "ary"

    # Check for Arabizi (Moroccan Darija written in Latin + digits)
    words = re.findall(r"[a-zA-Z0-9']+", text)
    if not words:
        return "ary" if ar_count > 0 else "en"

    arabizi_hits = len(_ARABIZI_WORD_RE.findall(text)) + len(_ARABIZI_DIGIT_LETTER_RE.findall(text))
    if arabizi_hits >= 2 or (len(words) <= 5 and arabizi_hits >= 1):
        return "ary"
    return "en"


def _is_all_caps_shouting(text: str) -> bool:
    """Return True if an English sentence is written entirely in ALL CAPS (shouting),
    so we don't mistakenly treat regular shouted words as acronyms.
    """
    lat_words = re.findall(r"[a-zA-Z]{2,}", text)
    if len(lat_words) < 3:
        return False
    upper_words = sum(1 for w in lat_words if w.isupper())
    return (upper_words / len(lat_words)) >= 0.75


_SENTINEL_POOL = [
    "1983", "2047", "1961", "2079", "1937", "2019", "1953", "2085",
    "1974", "2063", "1948", "2091", "1926", "2035", "1994", "2058",
]


def _next_sentinel(text: str, mapping: Dict[str, str], start: int = 9901) -> str:
    """Pick a distinct-prefix 4-digit numeric sentinel absent from text and mapping."""
    for cand in _SENTINEL_POOL:
        if cand not in text and cand not in mapping:
            return cand
    code = start + len(mapping)
    while str(code) in text or str(code) in mapping:
        code += 1
    return str(code)


def is_non_translatable(text: str) -> bool:
    """Return True if the entire input is non-translatable (URL, email, pure acronym,
    code identifier, phone/number, symbols/emoji) and should be returned verbatim.
    """
    s = text.strip()
    if not s:
        return True
    # Pure numbers, punctuation, symbols, emojis
    if not _ARABIC_CHAR_RE.search(s) and not _LATIN_CHAR_RE.search(s):
        return True
    # Protect all non-translatable spans and check if any real translatable words remain
    protected, mapping = protect_entities(s, direction="auto")
    if not mapping:
        return False
    # Strip sentinels, digits, and punctuation
    remainder = protected
    for sentinel in mapping:
        remainder = remainder.replace(sentinel, "")
    remainder = re.sub(r"[\d\s\W_]+", "", remainder)
    return len(remainder) == 0


def protect_entities(text: str, direction: str = "auto") -> Tuple[str, Dict[str, str]]:
    """Detect and protect acronyms, brands, URLs, emails, code identifiers, numbers/IDs,
    and embedded non-translatable terms using model-native 4-digit numeric sentinels
    (verified 100% preserved by MarianMT in both EN->ARY and ARY->EN).
    """
    if not text:
        return text, {}

    mapping: Dict[str, str] = {}
    working = text

    def _replace_match(match: re.Match[str]) -> str:
        val = match.group(0)
        # Skip short pure numbers (< 6 digits) so normal dates/ages/quantities translate naturally
        if re.fullmatch(r"\d{1,5}", val.strip()):
            return val
        sentinel = _next_sentinel(working, mapping)
        mapping[sentinel] = val
        return sentinel

    # 1. Apply priority structured patterns (code, URLs, domains, handles, files, phones, IDs, brands)
    for kind, pat in _PROTECT_PATTERNS:
        if kind == "phone":
            # Only protect phone-like strings with at least 7 digits
            def _phone_repl(m: re.Match[str]) -> str:
                val = m.group(0)
                if len(re.findall(r"\d", val)) < 7:
                    return val
                sentinel = _next_sentinel(working, mapping)
                mapping[sentinel] = val
                return sentinel
            working = pat.sub(_phone_repl, working)
        else:
            working = pat.sub(_replace_match, working)

    # 2. Protect ALL-CAPS acronyms (unless the user is shouting an entire English sentence in ALL CAPS)
    shouting = _is_all_caps_shouting(working)
    if not shouting:
        def _acronym_repl(m: re.Match[str]) -> str:
            val = m.group(0)
            base = val[:-1] if val.endswith("s") and len(val) >= 3 else val
            if base in _COMMON_UPPER_STOPWORDS:
                return val
            sentinel = _next_sentinel(working, mapping)
            mapping[sentinel] = val
            return sentinel

        working = _ACRONYM_RE.sub(_acronym_repl, working)

    # 3. For Arabic-script Darija -> English, protect any remaining embedded Latin tech/brand spans
    has_arabic = len(_ARABIC_CHAR_RE.findall(working)) >= 3
    if has_arabic and direction in ("ary_to_en", "auto"):
        def _embedded_latin_repl(m: re.Match[str]) -> str:
            val = m.group(0)
            # Don't protect if it's purely digits (already a sentinel)
            if val.isdigit():
                return val
            sentinel = _next_sentinel(working, mapping)
            mapping[sentinel] = val
            return sentinel

        working = _EMBEDDED_LATIN_RE.sub(_embedded_latin_repl, working)

    # 4. Merge adjacent protected sentinels separated only by whitespace (e.g. "GPU RTX 4090")
    #    into a single sentinel so NMT never drifts digits between back-to-back numbers.
    if len(mapping) >= 2:
        sentinel_union = "|".join(re.escape(k) for k in mapping)
        adj_re = re.compile(rf"\b({sentinel_union})(?:\s+({sentinel_union}))+\b")

        def _merge_adj(m: re.Match[str]) -> str:
            parts = m.group(0).split()
            merged_orig = " ".join(mapping[p] for p in parts)
            keep = parts[0]
            mapping[keep] = merged_orig
            for p in parts[1:]:
                mapping.pop(p, None)
            return keep

        working = adj_re.sub(_merge_adj, working)

    return working, mapping


def restore_entities(text: str, mapping: Dict[str, str]) -> str:
    """Restore protected acronyms/entities cleanly with natural Arabic & English spacing."""
    if not mapping or not text:
        return text

    out = text
    for sentinel, original in mapping.items():
        if sentinel in out:
            # Clean Arabic prefix glued onto a Latin acronym/brand (e.g. "ال4170" -> "GPU", "ف5280" -> "ف GitHub")
            out = re.sub(rf"(?<!\S)ال{re.escape(sentinel)}", original, out)
            out = re.sub(rf"(?<!\S)([فبلوك]){re.escape(sentinel)}", rf"\1 {original}", out)
            out = out.replace(sentinel, f" {original} ")

    # Clean any double spaces introduced during restoration
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([.,!?؟;:])", r"\1", out)
    return out.strip()


# Closed-class English discourse words that should not be capitalized immediately after a comma
_POST_COMMA_LOWER_RE = re.compile(
    r",\s+(And|But|Or|So|Yet|Because|Since|Especially|Even|Although|Though|However|"
    r"While|When|Where|If|Unless|Until|Before|After|Which|Who|That|Not|Just|Still|Also)\b"
)


_CONTRACTION_T_RE = re.compile(
    r"\b(didn|wouldn|couldn|shouldn|wasn|weren|isn|aren|haven|hasn|hadn|don|doesn|won|can)'T\b"
)


def clean_english_output(text: str) -> str:
    """Fix minor mid-sentence comma-capitalization, contraction casing, and spacing artifacts."""
    if not text:
        return ""
    text = _CONTRACTION_T_RE.sub(r"\1't", text)
    text = _POST_COMMA_LOWER_RE.sub(lambda m: f", {m.group(1).lower()}", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = text.strip()
    # Capitalize first letter if normal English sentence starting lowercase (skip URLs/paths/identifiers)
    if text and text[0].islower() and not re.match(r"^(?:https?://|www\.|[a-z]+_[a-z0-9_]+|[a-z]+[A-Z])", text):
        text = text[0].upper() + text[1:]
    return text


def split_sentences(text: str, max_chars: int = 520) -> List[Tuple[str, str]]:
    """Split text into (sentence, separator) pairs preserving paragraph breaks.

    Keeps full multi-clause sentences (up to max_chars=520, ~175 tokens) intact so
    long-distance discourse links (e.g. 'ماشي حيت ... راه ... حيث ...') stay connected.
    Only packs comma/semicolon clauses into balanced chunks when a single sentence
    exceeds max_chars.
    """
    if not text:
        return []
    result: List[Tuple[str, str]] = []
    paragraphs = text.split("\n")
    for p_idx, para in enumerate(paragraphs):
        para_stripped = para.strip()
        if not para_stripped:
            if p_idx < len(paragraphs) - 1:
                result.append(("", "\n"))
            continue
        sents = _SENTENCE_SPLIT_RE.split(para_stripped)
        for s_idx, sent in enumerate(sents):
            sent = sent.strip()
            if not sent:
                continue
            end_sep = " " if s_idx < len(sents) - 1 else ("\n" if p_idx < len(paragraphs) - 1 else "")
            if len(sent) > max_chars:
                clauses = re.split(r"(?<=[,;،؛])\s+", sent)
                chunks: List[str] = []
                cur = ""
                for cl in clauses:
                    if not cur:
                        cur = cl
                    elif len(cur) + 1 + len(cl) <= max_chars:
                        cur = f"{cur} {cl}"
                    else:
                        chunks.append(cur)
                        cur = cl
                if cur:
                    chunks.append(cur)
                for c_idx, ch in enumerate(chunks):
                    sep = " " if c_idx < len(chunks) - 1 else end_sep
                    result.append((ch, sep))
            else:
                result.append((sent, end_sep))
    return result
