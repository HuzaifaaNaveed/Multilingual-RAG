import re
import arabic_reshaper
from bidi.algorithm import get_display
from langdetect import detect, LangDetectException
from lingua import Language, LanguageDetectorBuilder
from utils.logger import get_logger

logger = get_logger("text_utils")

RESHAPER_CONFIG = {
    'language'          : 'Urdu',
    'support_ligatures' : True,
    'RIAL SIGN'         : True,
}

_detector = LanguageDetectorBuilder.from_languages(
    Language.ENGLISH,
    Language.URDU,
).build()

reshaper = arabic_reshaper.ArabicReshaper(configuration=RESHAPER_CONFIG)

FIX_URDU = False


def fix_urdu_text(text: str) -> str:
    try:
        reshaped = reshaper.reshape(text)
        fixed    = get_display(reshaped)
        return fixed
    except Exception as e:
        logger.warning(f"Could not fix Urdu text: {e}")
        return text


def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "unknown"

    has_urdu_script  = bool(re.search(r'[\u0600-\u06FF]', text))
    has_latin_script = bool(re.search(r'[a-zA-Z]', text))

    if has_urdu_script and has_latin_script:
        return "mixed"

    if has_urdu_script:
        return "urdu"

    if has_latin_script:
        detected = _detector.detect_language_of(text)
        if detected == Language.URDU:
            return "roman_urdu"
        return "english"

    return "unknown"


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace('\x00', '').replace('\x0c', '')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)

    lines = [line.strip() for line in text.splitlines()]
    text  = '\n'.join(line for line in lines if line)

    return text.strip()


def process_text(text: str, doc_language: str = None, fix_urdu: bool = FIX_URDU) -> dict:
    cleaned = clean_text(text)

    if not cleaned:
        return {"text": "", "language": "unknown"}

    language = doc_language if doc_language else detect_language(cleaned)
    logger.debug(f"Language: {language} | Preview: {cleaned[:60]!r}")

    if language == "urdu" and fix_urdu:
        cleaned = fix_urdu_text(cleaned)

    return {
        "text"    : cleaned,
        "language": language
    }