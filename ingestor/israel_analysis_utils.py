import re
from collections import Counter
from functools import lru_cache

WORD_RE = re.compile(r"[A-Za-z0-9\u0590-\u05FF\u0600-\u06FF']+")
WORD_BOUNDARY_CLASS = "A-Za-z0-9\u0590-\u05FF\u0600-\u06FF"

ISRAEL_TERMS = {
    "en": {
        "israel",
        "israeli",
        "jerusalem",
        "gaza",
        "west bank",
        "idf",
        "knesset",
        "netanyahu",
        "palestinian",
        "palestine",
        "tel aviv",
        "hamas",
        "hezbollah",
    },
    "he": {
        "ישראל",
        "ישראלי",
        "ירושלים",
        "עזה",
        "גדה",
        "כנסת",
        "נתניהו",
        "פלסטיני",
        "פלסטין",
        "חמאס",
        "חיזבאללה",
        "צהל",
        'צה"ל',
    },
    "ar": {
        "إسرائيل",
        "اسرائيل",
        "إسرائيلي",
        "اسرائيلي",
        "القدس",
        "غزة",
        "الضفة",
        "الكنيست",
        "نتنياهو",
        "فلسطين",
        "فلسطيني",
        "حماس",
        "حزب الله",
    },
}

FRAME_TERMS = {
    "security": {
        "en": {
            "attack",
            "missile",
            "army",
            "military",
            "operation",
            "strike",
            "hostage",
            "border",
            "raid",
        },
        "he": {"תקיפה", "טיל", "צבא", "מבצע", "חטוף", "גבול", "פשיטה", "ירי", "בטחון"},
        "ar": {"هجوم", "صاروخ", "جيش", "عملية", "ضربة", "رهينة", "حدود", "غارة", "أمن"},
    },
    "diplomacy": {
        "en": {
            "ceasefire",
            "talks",
            "negotiation",
            "summit",
            "mediator",
            "united nations",
            "truce",
            "agreement",
        },
        "he": {
            "הפסקת אש",
            "שיחות",
            "משא ומתן",
            "פסגה",
            "תיווך",
            'או"ם',
            "הסכם",
            "הבנות",
        },
        "ar": {
            "وقف إطلاق النار",
            "محادثات",
            "تفاوض",
            "قمة",
            "وساطة",
            "الأمم المتحدة",
            "هدنة",
            "اتفاق",
        },
    },
    "domestic": {
        "en": {
            "coalition",
            "opposition",
            "election",
            "cabinet",
            "minister",
            "protest",
            "parliament",
            "government",
        },
        "he": {
            "קואליציה",
            "אופוזיציה",
            "בחירות",
            "קבינט",
            "שר",
            "מחאה",
            "ממשלה",
            "פרלמנט",
        },
        "ar": {
            "ائتلاف",
            "معارضة",
            "انتخابات",
            "حكومة",
            "وزير",
            "احتجاج",
            "برلمان",
            "مجلس الوزراء",
        },
    },
    "humanitarian": {
        "en": {
            "civilian",
            "aid",
            "hospital",
            "refugee",
            "hunger",
            "casualty",
            "humanitarian",
            "children",
        },
        "he": {"אזרח", "סיוע", "בית חולים", "פליט", "רעב", "נפגע", "הומניטרי", "ילדים"},
        "ar": {"مدني", "مساعدات", "مستشفى", "لاجئ", "جوع", "ضحايا", "إنساني", "أطفال"},
    },
    "legal": {
        "en": {
            "icj",
            "icc",
            "international law",
            "war crime",
            "genocide",
            "sanction",
            "resolution",
        },
        "he": {"בית הדין", "פשע מלחמה", "משפט בינלאומי", "סנקציה", "רזולוציה", "אישום"},
        "ar": {"محكمة", "قانون دولي", "جريمة حرب", "إبادة", "عقوبات", "قرار"},
    },
    "economy": {
        "en": {"budget", "market", "trade", "sanctions", "inflation", "investment", "currency"},
        "he": {"תקציב", "שוק", "סחר", "סנקציות", "אינפלציה", "השקעה", "מטבע"},
        "ar": {"ميزانية", "سوق", "تجارة", "عقوبات", "تضخم", "استثمار", "عملة"},
    },
}

CRITICAL_WEIGHTS = {
    "en": {
        "occupation": 1.2,
        "far-right": 1.0,
        "bombardment": 1.2,
        "massacre": 1.3,
        "genocide": 1.5,
        "war crime": 1.5,
        "siege": 1.1,
        "settler": 1.0,
        "annexation": 1.1,
        "apartheid": 1.3,
        "indiscriminate": 1.0,
        "civilian deaths": 1.1,
        "collective punishment": 1.3,
        "blockade": 1.0,
        "crackdown": 0.9,
    },
    "he": {
        "כיבוש": 1.2,
        "ימין קיצוני": 1.0,
        "הפצצה": 1.2,
        "טבח": 1.3,
        "פשע מלחמה": 1.5,
        "מצור": 1.1,
        "מתנחל": 1.0,
        "סיפוח": 1.1,
        "אפרטהייד": 1.3,
        "הרג אזרחים": 1.2,
        "ענישה קולקטיבית": 1.3,
        "חוסר מידתיות": 1.0,
    },
    "ar": {
        "احتلال": 1.2,
        "يمين متطرف": 1.0,
        "قصف": 1.2,
        "مجزرة": 1.3,
        "إبادة": 1.5,
        "جريمة حرب": 1.5,
        "حصار": 1.1,
        "مستوطن": 1.0,
        "ضم": 1.1,
        "فصل عنصري": 1.3,
        "قتل مدنيين": 1.2,
        "عقاب جماعي": 1.3,
    },
}

SUPPORTIVE_WEIGHTS = {
    "en": {
        "self-defense": 1.4,
        "self defense": 1.4,
        "terrorist": 1.0,
        "terrorists": 1.0,
        "terror attack": 1.1,
        "terror network": 0.95,
        "acts of terror": 0.95,
        "shin bet": 1.0,
        "israel security agency": 1.0,
        "idf": 1.0,
        "murdered israelis": 1.25,
        "israelis were murdered": 1.25,
        "murdered three israelis": 1.25,
        "counterterrorism": 1.2,
        "counter-terrorism": 1.2,
        "hostage rescue": 1.2,
        "security operation": 1.0,
        "deterrence": 1.0,
        "precision strike": 1.1,
        "right to defend": 1.3,
        "right of self-defense": 1.3,
        "defensive operation": 1.1,
        "terror infrastructure": 1.1,
        "protect civilians": 1.0,
    },
    "he": {
        "הגנה עצמית": 1.4,
        "הגנה": 0.9,
        "לוחמה בטרור": 1.2,
        "סיכול טרור": 1.2,
        "חילוץ חטופים": 1.2,
        "מבצע ביטחוני": 1.0,
        "הרתעה": 1.0,
        "תקיפה ממוקדת": 1.1,
        "זכות להגנה עצמית": 1.3,
        "הגנה על אזרחים": 1.0,
    },
    "ar": {
        "دفاع عن النفس": 1.4,
        "مكافحة الإرهاب": 1.2,
        "تحرير رهائن": 1.2,
        "عملية أمنية": 1.0,
        "ردع": 1.0,
        "ضربة دقيقة": 1.1,
        "حق الدفاع عن النفس": 1.3,
        "حماية المدنيين": 1.0,
        "تفكيك بنية الإرهاب": 1.1,
    },
}

NEGATION_WEAK_TERMS = {
    "en": {
        "not",
        "no",
        "without",
        "never",
    },
    "he": {"לא", "ללא", "אין"},
    "ar": {"لا", "ليس", "دون"},
}

NEGATION_REVERSAL_TERMS = {
    "en": {
        "deny",
        "denies",
        "denied",
        "reject",
        "rejects",
        "rejected",
        "dispute",
        "disputes",
        "disputed",
        "refute",
        "refutes",
        "refuted",
    },
    "he": {"מכחיש", "הכחיש", "דוחה", "דחתה", "שלל", "שולל"},
    "ar": {"نفى", "ينفي", "تنفي", "رفض", "يرفض", "ترفض"},
}

STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "this",
    "from",
    "about",
    "have",
    "has",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "said",
    "news",
    "update",
    "latest",
    "more",
    "into",
    "over",
    "ישראל",
    "עזה",
    "القدس",
    "غزة",
}

TONE_LABELS = {"supportive", "neutral", "critical"}


def normalize_lang(lang: str | None) -> str:
    if lang in {"en", "he", "ar"}:
        return lang
    return "en"


def _lower_text(text: str) -> str:
    return (text or "").lower()


@lru_cache(maxsize=2048)
def _bounded_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(_lower_text(term))
    return re.compile(fr"(?<![{WORD_BOUNDARY_CLASS}]){escaped}(?![{WORD_BOUNDARY_CLASS}])")


def _contains_term(haystack: str, term: str) -> bool:
    if not haystack or not term:
        return False
    return bool(_bounded_pattern(term).search(haystack))


def _term_hits(text: str, terms: set[str]) -> set[str]:
    haystack = _lower_text(text)
    hits: set[str] = set()
    for term in terms:
        if _contains_term(haystack, term):
            hits.add(term)
    return hits


def _has_any_term(context: str, terms: set[str]) -> bool:
    if not context or not terms:
        return False
    return any(_contains_term(context, term) for term in terms)


def _negation_flags_near(
    haystack: str,
    term: str,
    weak_negations: set[str],
    reversal_negations: set[str],
    window: int = 28,
) -> tuple[bool, bool]:
    if not haystack or not term:
        return False, False

    weak = False
    reversal = False
    for match in _bounded_pattern(term).finditer(haystack):
        left = max(0, match.start() - window)
        right = min(len(haystack), match.end() + window)
        context = haystack[left:right]
        weak = weak or _has_any_term(context, weak_negations)
        reversal = reversal or _has_any_term(context, reversal_negations)
        if weak and reversal:
            return weak, reversal

    return weak, reversal


def _weighted_hits(
    title: str,
    text: str,
    weights: dict[str, float],
    weak_negations: set[str],
    reversal_negations: set[str],
    invert_weak_negation: bool,
) -> tuple[float, set[str]]:
    title_lower = _lower_text(title)
    text_lower = _lower_text(text)
    score = 0.0
    hits: set[str] = set()

    for term, base_weight in weights.items():
        term_lower = _lower_text(term)
        if not term_lower:
            continue

        in_title = _contains_term(title_lower, term_lower)
        in_text = _contains_term(text_lower, term_lower)
        if not in_title and not in_text:
            continue

        hits.add(term)
        weight = float(base_weight)
        contribution = (1.45 * weight if in_title else 0.0) + (1.0 * weight if in_text else 0.0)

        title_weak, title_reversal = _negation_flags_near(
            title_lower,
            term_lower,
            weak_negations,
            reversal_negations,
        )
        text_weak, text_reversal = _negation_flags_near(
            text_lower,
            term_lower,
            weak_negations,
            reversal_negations,
        )
        has_weak = title_weak or text_weak
        has_reversal = title_reversal or text_reversal

        if has_reversal:
            contribution *= -0.55
        elif has_weak:
            contribution *= -0.55 if invert_weak_negation else 0.35
        score += contribution

    return score, hits


def _security_narrative_bonus(title: str, text: str, lang: str) -> float:
    lang_key = normalize_lang(lang)
    combined = _lower_text(f"{title or ''}\n{text or ''}")

    if lang_key == "en":
        terror_terms = {
            "terrorist",
            "terrorists",
            "terror attack",
            "shooting attack",
            "terror network",
            "acts of terror",
        }
        israeli_security_terms = {
            "idf",
            "shin bet",
            "israel security agency",
            "apprehended",
            "captured",
            "thwarted",
            "foiled",
        }
        victim_framing_terms = {
            "murdered israelis",
            "israelis were murdered",
            "murdered three israelis",
            "three israelis were murdered",
        }

        terror_hit = any(_contains_term(combined, term) for term in terror_terms)
        security_hit = any(_contains_term(combined, term) for term in israeli_security_terms)
        victim_hit = any(_contains_term(combined, term) for term in victim_framing_terms)

        bonus = 0.0
        if terror_hit and security_hit:
            bonus += 1.0
        if victim_hit:
            bonus += 0.75
        return bonus

    return 0.0


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for raw in WORD_RE.findall((text or "").lower()):
        token = raw.strip("'")
        if len(token) < 3:
            continue
        if token in STOPWORDS:
            continue
        out.append(token)
    return out


def first_sentence(text: str) -> str:
    flat = " ".join((text or "").split())
    if not flat:
        return ""
    for sep in (". ", "? ", "! ", "؟ "):
        if sep in flat:
            return flat.split(sep, 1)[0].strip()
    return flat


def to_snippet(text: str, max_chars: int = 260) -> str:
    base = first_sentence(text)
    if len(base) <= max_chars:
        return base
    return base[:max_chars].rstrip() + "..."


def detect_israel_relevance(title: str, text: str, lang: str) -> tuple[bool, float, list[str]]:
    lang_key = normalize_lang(lang)
    terms = ISRAEL_TERMS[lang_key]

    title_hits = _term_hits(title, terms)
    text_hits = _term_hits(text, terms)

    score = (2.0 * len(title_hits)) + (1.0 * len(text_hits))

    title_tokens = set(tokenize(title))
    text_tokens = set(tokenize(text)[:350])
    token_hits = {
        term
        for term in terms
        if " " not in term and _lower_text(term) in (title_tokens | text_tokens)
    }
    score += 0.6 * len(token_hits)

    relevant = score >= 2.2
    matched = sorted({*title_hits, *text_hits, *token_hits})
    return relevant, round(score, 3), matched[:10]


def classify_frame(title: str, text: str, lang: str) -> tuple[str, dict[str, float]]:
    lang_key = normalize_lang(lang)
    combined = f"{title or ''}\n{text or ''}"
    scores: dict[str, float] = {}

    for frame, by_lang in FRAME_TERMS.items():
        terms = by_lang[lang_key]
        hit_count = len(_term_hits(combined, terms))
        title_count = len(_term_hits(title or "", terms))
        score = (1.6 * title_count) + float(hit_count)
        scores[frame] = round(score, 3)

    best = max(scores.items(), key=lambda item: item[1])
    if best[1] <= 0.0:
        return "mixed", scores
    return best[0], scores


def classify_tone(title: str, text: str, lang: str) -> tuple[str, float]:
    lang_key = normalize_lang(lang)
    critical_score, _ = _weighted_hits(
        title or "",
        text or "",
        CRITICAL_WEIGHTS[lang_key],
        NEGATION_WEAK_TERMS[lang_key],
        NEGATION_REVERSAL_TERMS[lang_key],
        invert_weak_negation=False,
    )
    supportive_score, _ = _weighted_hits(
        title or "",
        text or "",
        SUPPORTIVE_WEIGHTS[lang_key],
        NEGATION_WEAK_TERMS[lang_key],
        NEGATION_REVERSAL_TERMS[lang_key],
        invert_weak_negation=True,
    )
    supportive_score += _security_narrative_bonus(title or "", text or "", lang_key)

    evidence = abs(critical_score) + abs(supportive_score)
    if evidence < 0.35:
        return "neutral", 0.0

    net = supportive_score - critical_score
    tone_score = net / max(evidence, 1e-6)

    if abs(net) < 0.2 or abs(tone_score) < 0.12:
        return "neutral", round(tone_score, 3)
    if tone_score >= 0.16:
        return "supportive", round(tone_score, 3)
    if tone_score <= -0.16:
        return "critical", round(tone_score, 3)
    return "neutral", round(tone_score, 3)


def normalize_tone_label(value: str | None, fallback: str = "neutral") -> str:
    lowered = (value or "").strip().lower()
    aliases = {
        "label_0": "critical",
        "label_1": "neutral",
        "label_2": "supportive",
        "negative": "critical",
        "positive": "supportive",
        "critical toward israel": "critical",
        "neutral toward israel": "neutral",
        "supportive of israel": "supportive",
    }
    normalized = aliases.get(lowered, lowered)
    if normalized in TONE_LABELS:
        return normalized
    return fallback


def tone_score_from_confidence(label: str, confidence: float) -> float:
    clipped = max(0.0, min(float(confidence), 1.0))
    normalized = normalize_tone_label(label)
    if normalized == "supportive":
        return round(clipped, 3)
    if normalized == "critical":
        return round(-clipped, 3)
    return 0.0


def choose_final_tone(
    *,
    rule_tone: str,
    rule_score: float,
    model_label: str | None,
    model_confidence: float | None,
    model_margin: float | None,
    min_confidence: float = 0.76,
    min_margin: float = 0.18,
    neutral_override_confidence_critical: float = 0.86,
    neutral_override_margin_critical: float = 0.24,
    neutral_override_confidence_supportive: float = 0.8,
    neutral_override_margin_supportive: float = 0.2,
    contradiction_confidence: float = 0.9,
    contradiction_margin: float = 0.3,
) -> tuple[str, float, str]:
    normalized_rule = normalize_tone_label(rule_tone)
    normalized_model = normalize_tone_label(model_label) if model_label else None
    conf = float(model_confidence or 0.0)
    margin = float(model_margin or 0.0)

    if not normalized_model:
        return normalized_rule, round(float(rule_score), 3), "rule"

    if normalized_model == normalized_rule:
        if conf >= float(min_confidence) and margin >= float(min_margin):
            return normalized_model, tone_score_from_confidence(normalized_model, conf), "model"
        return normalized_rule, round(float(rule_score), 3), "rule"

    # Avoid turning neutral rule labels into polarized tone too aggressively.
    if normalized_rule == "neutral" and normalized_model in {"critical", "supportive"}:
        if normalized_model == "supportive":
            needs_conf = max(float(min_confidence), float(neutral_override_confidence_supportive))
            needs_margin = max(float(min_margin), float(neutral_override_margin_supportive))
        else:
            needs_conf = max(float(min_confidence), float(neutral_override_confidence_critical))
            needs_margin = max(float(min_margin), float(neutral_override_margin_critical))
        if conf >= needs_conf and margin >= needs_margin:
            return normalized_model, tone_score_from_confidence(normalized_model, conf), "model"
        return normalized_rule, round(float(rule_score), 3), "rule"

    # If model says neutral but rule found polarity, require very strong model certainty.
    if normalized_model == "neutral" and normalized_rule in {"critical", "supportive"}:
        needs_conf = max(
            float(min_confidence),
            float(neutral_override_confidence_critical),
            float(neutral_override_confidence_supportive),
        )
        needs_margin = max(
            float(min_margin),
            float(neutral_override_margin_critical),
            float(neutral_override_margin_supportive),
        )
        if conf >= needs_conf and margin >= needs_margin:
            return normalized_model, tone_score_from_confidence(normalized_model, conf), "model"
        return normalized_rule, round(float(rule_score), 3), "rule"

    # Critical/supportive contradiction should be rare; only override with very high confidence.
    needs_conf = max(float(min_confidence), float(contradiction_confidence))
    needs_margin = max(float(min_margin), float(contradiction_margin))
    if conf >= needs_conf and margin >= needs_margin:
        return normalized_model, tone_score_from_confidence(normalized_model, conf), "model"

    return normalized_rule, round(float(rule_score), 3), "rule"


def top_terms(text: str, limit: int = 8) -> list[str]:
    counts = Counter(tokenize(text))
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [token for token, _ in ranked[:limit]]
