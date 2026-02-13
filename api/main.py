import hashlib
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import psycopg2
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="TruthTrace Israel Monitor", version="4.0")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

SUPPORTED_LANGS = {"all", "en", "he", "ar"}
SUPPORTED_CONTENT_LANGS = {"en", "he", "ar"}
FRAME_ORDER = ["security", "diplomacy", "humanitarian", "domestic", "legal", "economy", "mixed"]
TONE_ORDER = ["critical", "neutral", "supportive"]
WORD_RE = re.compile(r"[A-Za-z0-9\u0590-\u05FF\u0600-\u06FF']+")
HEBREW_CHAR_RE = re.compile(r"[\u0590-\u05FF]")
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
GENERIC_ISRAEL_TERMS = {
    "israel",
    "israeli",
    "ישראל",
    "ישראלי",
    "إسرائيل",
    "اسرائيل",
    "إسرائيلي",
    "اسرائيلي",
}
TITLE_STOPWORDS = GENERIC_ISRAEL_TERMS | {
    "says",
    "say",
    "report",
    "reports",
    "update",
    "breaking",
    "live",
    "minister",
    "prime",
}
WIRE_TIME_WINDOW_HOURS = 36
FINGERPRINT_TIME_BUCKET_HOURS = 24
MAX_EVENT_ANCHOR_TERMS = 6


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


def env(name: str, default: Optional[str] = None) -> str:
    value = os.getenv(name, default)
    if not value:
        raise RuntimeError(f"Missing env var: {name}")
    return value


def get_conn():
    return psycopg2.connect(
        host=env("PGHOST"),
        port=int(env("PGPORT", "5432")),
        dbname=env("PGDATABASE"),
        user=env("PGUSER"),
        password=env("PGPASSWORD"),
    )


def normalize_lang(lang: str) -> Optional[str]:
    lowered = (lang or "all").strip().lower()
    if lowered not in SUPPORTED_LANGS:
        return None
    if lowered == "all":
        return None
    return lowered


def sanitize_days(days: int) -> int:
    return max(1, min(90, int(days)))


def dt_to_iso(value: Optional[datetime]) -> Optional[str]:
    if not value:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def to_float(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return fallback


def detect_content_lang(title: str, summary: str, fallback: str = "en") -> str:
    text = f"{title or ''}\n{summary or ''}"
    normalized_fallback = fallback if fallback in SUPPORTED_CONTENT_LANGS else "en"
    if not text.strip():
        return normalized_fallback

    he_count = len(HEBREW_CHAR_RE.findall(text))
    ar_count = len(ARABIC_CHAR_RE.findall(text))
    latin_count = len(re.findall(r"[A-Za-z]", text))
    total_letters = he_count + ar_count + latin_count

    if total_letters <= 0:
        return normalized_fallback

    he_ratio = he_count / float(total_letters)
    ar_ratio = ar_count / float(total_letters)
    en_ratio = latin_count / float(total_letters)

    if he_count >= 2 and he_ratio >= 0.34 and he_count >= int(ar_count * 1.3):
        return "he"
    if ar_count >= 2 and ar_ratio >= 0.34 and ar_count >= int(he_count * 1.3):
        return "ar"
    if latin_count >= 2 and (en_ratio >= 0.4 or latin_count >= (he_count + ar_count)):
        return "en"
    if he_count > 0:
        return "he"
    if ar_count > 0:
        return "ar"
    return normalized_fallback


def parse_terms(text: str, limit: int = 8) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in WORD_RE.findall((text or "").lower()):
        token = raw.strip("'")
        if len(token) < 3 or token in seen:
            continue
        if token in GENERIC_ISRAEL_TERMS:
            continue
        seen.add(token)
        out.append(token)
        if len(out) >= limit:
            break
    return out


def _clean_preview_text(text: str) -> str:
    compact = " ".join((text or "").split()).strip()
    compact = compact.replace("…", "...")
    compact = re.sub(r"\.{4,}", "...", compact)
    compact = re.sub(r"\s+\.\.\.$", "...", compact)
    return compact


def summarize_text(text: str, max_chars: int = 420) -> tuple[str, bool]:
    compact = _clean_preview_text(text)
    if len(compact) <= max_chars:
        return compact, False

    sliced = compact[: max_chars - 3].rstrip()
    sentence_cut = max(
        sliced.rfind(". "),
        sliced.rfind("! "),
        sliced.rfind("? "),
        sliced.rfind("؟ "),
    )
    if sentence_cut >= int(max_chars * 0.55):
        sliced = sliced[: sentence_cut + 1].rstrip()
    else:
        word_cut = sliced.rfind(" ")
        if word_cut >= int(max_chars * 0.72):
            sliced = sliced[:word_cut].rstrip()

    tail_trimmed = re.sub(r"(?:[.\u2026]\s*)+$", "", sliced).rstrip()
    short_text = (tail_trimmed or sliced).rstrip() + "..."
    return short_text, True


def _normalize_text_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _extract_perspective_text(row: dict[str, Any]) -> str:
    title = " ".join((str(row.get("title") or "")).split()).strip()
    title_key = _normalize_text_key(title)
    candidates = [
        str(row.get("summary") or ""),
        str(row.get("snippet") or ""),
    ]

    for raw in candidates:
        candidate = " ".join(raw.split()).strip()
        if not candidate:
            continue
        candidate_key = _normalize_text_key(candidate)
        if title_key and candidate_key == title_key:
            continue

        if title and title_key and candidate_key.startswith(title_key):
            stripped = candidate[len(title) :].lstrip(" -:|,.;")
            if len(stripped) >= 36:
                candidate = stripped
            else:
                continue

        return _clean_preview_text(candidate)

    return ""


def build_perspective_preview(
    row: dict[str, Any],
    max_chars: int = 420,
) -> dict[str, Any]:
    full_text = _extract_perspective_text(row)
    if not full_text:
        return {"short_text": "", "full_text": "", "truncated": False}

    short_text, truncated = summarize_text(full_text, max_chars=max_chars)
    return {
        "short_text": short_text,
        "full_text": full_text,
        "truncated": bool(truncated),
    }


def normalize_title(title: str) -> str:
    tokens: list[str] = []
    for raw in WORD_RE.findall((title or "").lower()):
        token = raw.strip("'")
        if len(token) < 3:
            continue
        if token in TITLE_STOPWORDS:
            continue
        tokens.append(token)
        if len(tokens) >= 18:
            break
    return " ".join(tokens)


def build_content_terms(
    title: str,
    summary: str,
    seed_terms: list[str],
    limit: int = 22,
) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []

    for raw in seed_terms or []:
        token = str(raw or "").strip().lower()
        if len(token) < 3 or token in seen or token in GENERIC_ISRAEL_TERMS:
            continue
        seen.add(token)
        out.append(token)
        if len(out) >= limit:
            return out

    for token in parse_terms(f"{title or ''} {summary or ''}", limit=limit):
        if token in seen:
            continue
        seen.add(token)
        out.append(token)
        if len(out) >= limit:
            break
    return out


def detect_wire_service(title: str, summary: str, source_name: str = "") -> str:
    text = f"{title or ''} {summary or ''} {source_name or ''}".lower()
    if "reuters" in text or "رويترز" in text:
        return "reuters"
    if "associated press" in text or "ap news" in text or "apnews" in text:
        return "associated_press"
    if "agence france-presse" in text or "agence france presse" in text:
        return "afp"
    if "وكالة فرانس برس" in text:
        return "afp"
    if re.search(r"\bafp\b", text):
        return "afp"
    return ""


def dt_to_bucket(value: Any, bucket_hours: int = FINGERPRINT_TIME_BUCKET_HOURS) -> str:
    if not isinstance(value, datetime):
        return "na"

    dt_val = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    dt_utc = dt_val.astimezone(timezone.utc)
    bucket_size = max(1, int(bucket_hours)) * 3600
    bucket_id = int(dt_utc.timestamp()) // bucket_size
    return str(bucket_id)


def build_event_fingerprint(
    *,
    lang: str,
    frame: str,
    article_dt: Any,
    normalized_title: str,
    title_terms: list[str],
    story_terms: list[str],
) -> str:
    anchor_terms: list[str] = []
    seen: set[str] = set()
    for raw in (title_terms or []) + (story_terms or []):
        token = str(raw or "").strip().lower()
        if len(token) < 3 or token in seen or token in GENERIC_ISRAEL_TERMS:
            continue
        seen.add(token)
        anchor_terms.append(token)
        if len(anchor_terms) >= MAX_EVENT_ANCHOR_TERMS:
            break

    title_core = " ".join((normalized_title or "").split()[:8]).strip().lower()
    bucket = dt_to_bucket(article_dt)
    material = "|".join(
        [
            lang or "en",
            frame or "mixed",
            bucket,
            ",".join(anchor_terms),
            title_core,
        ]
    )
    return hashlib.sha1(material.encode("utf-8")).hexdigest()[:16]


def canonicalize_url(url: str) -> str:
    raw_url = (url or "").strip()
    if not raw_url:
        return ""

    parsed = urlparse(raw_url)
    if not parsed.netloc and parsed.path.startswith("http"):
        parsed = urlparse(parsed.path)

    host = (parsed.netloc or "").lower().strip()
    if not host:
        return raw_url

    if "@" in host:
        host = host.split("@", 1)[1]
    if ":" in host:
        host = host.split(":", 1)[0]

    for prefix in ("www.", "m.", "mobile.", "amp."):
        if host.startswith(prefix):
            host = host[len(prefix) :]

    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]

    clean_query: list[tuple[str, str]] = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=False):
        lowered_key = key.lower()
        if lowered_key.startswith("utm_"):
            continue
        if lowered_key in {"fbclid", "gclid", "igshid", "mc_cid", "mc_eid", "ref", "ref_src"}:
            continue
        clean_query.append((key, value))

    return urlunparse(
        (
            parsed.scheme.lower() or "https",
            host,
            path,
            "",
            urlencode(clean_query, doseq=True),
            "",
        )
    )


def extract_site_domain(url: str, fallback_source: str = "") -> str:
    parsed = urlparse(url or "")
    host = (parsed.netloc or "").lower().strip()
    if not host:
        return fallback_source or "unknown"

    parts = [part for part in host.split(".") if part]
    if len(parts) < 2:
        return host
    if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "net", "gov", "ac"}:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / float(len(union))


def frame_label(frame: str) -> str:
    labels = {
        "security": "Security",
        "diplomacy": "Diplomacy",
        "humanitarian": "Humanitarian",
        "domestic": "Domestic Politics",
        "legal": "Legal",
        "economy": "Economy",
        "mixed": "Mixed",
    }
    return labels.get(frame, frame.title())


def tone_label(tone: str) -> str:
    labels = {
        "critical": "Critical",
        "neutral": "Neutral",
        "supportive": "Supportive",
    }
    return labels.get(tone, tone.title())


def build_distribution(counter: Counter[str], total: int, order: list[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for key in order:
        count = int(counter.get(key, 0))
        if count <= 0:
            continue
        pct = round((count * 100.0) / total, 1) if total > 0 else 0.0
        items.append({"key": key, "label": frame_label(key), "count": count, "pct": pct})
    return items


def build_tone_distribution(counter: Counter[str], total: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for key in TONE_ORDER:
        count = int(counter.get(key, 0))
        if count <= 0:
            continue
        pct = round((count * 100.0) / total, 1) if total > 0 else 0.0
        items.append({"key": key, "label": tone_label(key), "count": count, "pct": pct})
    return items


def fetch_window_meta(days: int, lang_filter: Optional[str]) -> dict[str, Any]:
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
              COUNT(*)::BIGINT AS total_articles,
              COUNT(*) FILTER (WHERE ia.is_relevant)::BIGINT AS relevant_articles,
              COUNT(DISTINCT s.id) FILTER (WHERE s.enabled)::BIGINT AS active_sources,
              MAX(COALESCE(ar.published_at, ar.fetched_at)) AS latest_published_at,
              MAX(ar.fetched_at) AS latest_fetch_at
            FROM articles_raw ar
            JOIN sources s ON s.id = ar.source_id
            LEFT JOIN israel_article_analysis ia ON ia.raw_id = ar.id
            WHERE COALESCE(ar.published_at, ar.fetched_at) >= NOW() - (%s * INTERVAL '1 day')
              AND (%s IS NULL OR s.lang = %s)
              AND s.enabled = TRUE;
            """,
            (days, lang_filter, lang_filter),
        )
        row = cur.fetchone()

    total_articles, relevant_articles, active_sources, latest_published, latest_fetch = row
    return {
        "total_articles": int(total_articles or 0),
        "relevant_articles": int(relevant_articles or 0),
        "active_sources": int(active_sources or 0),
        "latest_published_at": dt_to_iso(latest_published),
        "latest_fetch_at": dt_to_iso(latest_fetch),
    }


def fetch_relevant_rows(
    days: int,
    lang_filter: Optional[str],
    limit: int = 4000,
) -> list[dict[str, Any]]:
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
              ar.id,
              ar.title,
              ar.url,
              ar.summary,
              ar.published_at,
              ar.fetched_at,
              s.id AS source_id,
              s.name AS source_name,
              s.lang AS source_lang,
              ia.relevance_score,
              ia.matched_terms,
              ia.frame,
              ia.tone,
              ia.tone_score,
              ia.top_terms,
              ia.snippet
            FROM israel_article_analysis ia
            JOIN articles_raw ar ON ar.id = ia.raw_id
            JOIN sources s ON s.id = ar.source_id
            WHERE ia.is_relevant = TRUE
              AND COALESCE(ar.published_at, ar.fetched_at) >= NOW() - (%s * INTERVAL '1 day')
              AND (%s IS NULL OR s.lang = %s)
              AND s.enabled = TRUE
            ORDER BY COALESCE(ar.published_at, ar.fetched_at) DESC, ar.id DESC
            LIMIT %s;
            """,
            (days, lang_filter, lang_filter, limit),
        )
        rows = cur.fetchall()

    out: list[dict[str, Any]] = []
    for (
        raw_id,
        title,
        url,
        summary,
        published_at,
        fetched_at,
        source_id,
        source_name,
        source_lang,
        relevance_score,
        matched_terms,
        frame,
        tone,
        tone_score,
        top_terms,
        snippet,
    ) in rows:
        article_dt = published_at or fetched_at
        detected_lang = detect_content_lang(title or "", summary or "", source_lang or "en")
        if lang_filter and detected_lang != lang_filter:
            continue
        canonical_url = canonicalize_url(url or "")
        site_domain = extract_site_domain(canonical_url or (url or ""), source_name or "")
        lang_key = detected_lang
        site_key = f"{site_domain}|{lang_key}"
        normalized_title = normalize_title(title or "")
        title_terms = parse_terms(title or "", limit=8)
        story_terms = parse_terms(
            f"{title or ''} {summary or ''} {' '.join(top_terms or [])}",
            limit=14,
        )
        content_terms = build_content_terms(title or "", summary or "", story_terms, limit=22)
        wire_service = detect_wire_service(title or "", summary or "", source_name or "")
        event_fingerprint = build_event_fingerprint(
            lang=detected_lang,
            frame=frame or "mixed",
            article_dt=article_dt,
            normalized_title=normalized_title,
            title_terms=title_terms,
            story_terms=story_terms,
        )

        out.append(
            {
                "raw_id": int(raw_id),
                "title": title or "",
                "url": url or "",
                "canonical_url": canonical_url or (url or ""),
                "summary": summary or "",
                "article_dt": article_dt,
                "published_at": dt_to_iso(published_at),
                "source_id": int(source_id),
                "source_name": source_name or "",
                "source_lang": source_lang or "en",
                "article_lang": detected_lang,
                "site_domain": site_domain,
                "site_key": site_key,
                "site_label": site_domain,
                "normalized_title": normalized_title,
                "title_terms": title_terms,
                "story_terms": story_terms,
                "content_terms": content_terms,
                "wire_service": wire_service,
                "event_fingerprint": event_fingerprint,
                "relevance_score": to_float(relevance_score),
                "matched_terms": list(matched_terms or []),
                "frame": frame or "mixed",
                "tone": tone or "neutral",
                "tone_score": to_float(tone_score),
                "top_terms": list(top_terms or []),
                "snippet": snippet or "",
            }
        )
    return out


def dedupe_rows(
    rows: list[dict[str, Any]],
    title_window_hours: int = 72,
    syndication_window_hours: int = WIRE_TIME_WINDOW_HOURS,
) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda item: (
            item.get("article_dt") or datetime.min.replace(tzinfo=timezone.utc),
            item.get("relevance_score", 0.0),
        ),
        reverse=True,
    )

    deduped: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_site_title_times: dict[tuple[str, str], datetime] = {}
    seen_site_title_no_time: set[tuple[str, str]] = set()
    recent_by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in ordered:
        canonical_url = str(row.get("canonical_url") or "")
        if canonical_url and canonical_url in seen_urls:
            continue
        if canonical_url:
            seen_urls.add(canonical_url)

        site_key = str(row.get("site_key") or row.get("source_name") or "unknown")
        normalized_title = str(row.get("normalized_title") or "")
        dedupe_key = (site_key, normalized_title) if normalized_title else None
        row_dt = row.get("article_dt")

        if dedupe_key:
            if isinstance(row_dt, datetime):
                prior_dt = seen_site_title_times.get(dedupe_key)
                if prior_dt is not None:
                    gap_hours = abs((prior_dt - row_dt).total_seconds()) / 3600.0
                    if gap_hours <= float(title_window_hours):
                        continue
                seen_site_title_times[dedupe_key] = row_dt
            else:
                if dedupe_key in seen_site_title_no_time:
                    continue
                seen_site_title_no_time.add(dedupe_key)

        row_lang = str(row.get("article_lang") or row.get("source_lang") or "en")
        row_domain = str(row.get("site_domain") or row.get("source_name") or "unknown")
        row_wire = str(row.get("wire_service") or "")
        row_norm_title = normalized_title
        row_terms = {
            str(term or "").strip().lower()
            for term in (row.get("content_terms") or row.get("story_terms") or [])
            if len(str(term or "").strip()) >= 3
        }
        row_title_terms = {
            str(term or "").strip().lower()
            for term in (row.get("title_terms") or [])
            if len(str(term or "").strip()) >= 3
        }
        if not row_terms:
            row_terms = choose_story_terms(row)

        syndicated_duplicate = False
        candidates = recent_by_lang.get(row_lang, [])
        for prior in reversed(candidates[-180:]):
            prior_dt = prior.get("article_dt")
            if isinstance(row_dt, datetime) and isinstance(prior_dt, datetime):
                gap_hours = abs((prior_dt - row_dt).total_seconds()) / 3600.0
                if gap_hours > float(syndication_window_hours):
                    continue

            if prior.get("site_domain") == row_domain:
                continue

            prior_terms = set(prior.get("content_terms") or ())
            if not prior_terms:
                continue

            term_overlap = jaccard(row_terms, prior_terms)
            title_overlap = jaccard(
                row_title_terms,
                set(prior.get("title_terms") or ()),
            )
            prior_norm_title = str(prior.get("normalized_title") or "")
            same_title = bool(row_norm_title and row_norm_title == prior_norm_title)
            prior_wire = str(prior.get("wire_service") or "")
            same_wire = bool(row_wire and prior_wire and row_wire == prior_wire)
            any_wire = bool(row_wire or prior_wire)

            if same_title and term_overlap >= 0.72 and (
                same_wire or any_wire or title_overlap >= 0.8
            ):
                syndicated_duplicate = True
                break
            if any_wire and term_overlap >= 0.9 and title_overlap >= 0.5:
                syndicated_duplicate = True
                break

        if syndicated_duplicate:
            continue

        deduped.append(row)
        recent_by_lang[row_lang].append(
            {
                "article_dt": row_dt,
                "site_domain": row_domain,
                "normalized_title": row_norm_title,
                "wire_service": row_wire,
                "content_terms": row_terms,
                "title_terms": row_title_terms,
            }
        )

    return deduped


def build_overview(rows: list[dict[str, Any]], meta: dict[str, Any], days: int) -> dict[str, Any]:
    tone_counts: Counter[str] = Counter()
    frame_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    unique_sites: set[str] = set()

    latest_relevant_dt: Optional[datetime] = None

    for row in rows:
        tone_counts[row["tone"]] += 1
        frame_counts[row["frame"]] += 1
        lang_counts[str(row.get("article_lang") or row.get("source_lang") or "en")] += 1
        unique_sites.add(str(row.get("site_key") or row["source_name"]))
        row_dt = row.get("article_dt")
        if isinstance(row_dt, datetime):
            if latest_relevant_dt is None or row_dt > latest_relevant_dt:
                latest_relevant_dt = row_dt

    now_utc = datetime.now(timezone.utc)
    start_date = (now_utc - timedelta(days=days - 1)).date().isoformat()
    end_date = now_utc.date().isoformat()

    relevant_count = len(rows)
    raw_relevant_count = int(meta.get("relevant_articles", relevant_count))
    total_articles = int(meta.get("total_articles", 0))
    duplicates_removed = max(0, raw_relevant_count - relevant_count)

    return {
        "focus": "Israel",
        "window_days": days,
        "date_range": {"from": start_date, "to": end_date},
        "relevant_articles": relevant_count,
        "raw_relevant_articles": raw_relevant_count,
        "duplicates_removed": duplicates_removed,
        "total_articles": total_articles,
        "relevance_ratio": round((relevant_count * 100.0) / total_articles, 1)
        if total_articles > 0
        else 0.0,
        "active_sources": int(meta.get("active_sources", 0)),
        "sources_with_relevant": len(unique_sites),
        "latest_relevant_at": dt_to_iso(latest_relevant_dt),
        "latest_published_at": meta.get("latest_published_at"),
        "latest_fetch_at": meta.get("latest_fetch_at"),
        "tone_distribution": build_tone_distribution(tone_counts, relevant_count),
        "frame_distribution": build_distribution(frame_counts, relevant_count, FRAME_ORDER),
        "language_distribution": [
            {
                "key": lang,
                "label": {"en": "English", "he": "Hebrew", "ar": "Arabic"}.get(lang, lang),
                "count": int(count),
                "pct": round((int(count) * 100.0) / relevant_count, 1)
                if relevant_count > 0
                else 0.0,
            }
            for lang, count in sorted(lang_counts.items(), key=lambda item: item[0])
        ],
    }


def choose_story_terms(row: dict[str, Any]) -> set[str]:
    from_row = [term.lower().strip() for term in row.get("story_terms", []) if term]
    if from_row:
        return set(from_row[:10])

    explicit = [term.lower().strip() for term in row.get("top_terms", []) if term]
    filtered = [term for term in explicit if term not in GENERIC_ISRAEL_TERMS and len(term) >= 3]
    if filtered:
        return set(filtered[:8])

    fallback = parse_terms(f"{row.get('title', '')} {row.get('summary', '')}", limit=8)
    if fallback:
        return set(fallback)

    return {"israel"}


def build_story_summary(frame_counts: Counter[str], tone_counts: Counter[str]) -> str:
    dominant_frame = frame_label(frame_counts.most_common(1)[0][0]) if frame_counts else "Mixed"
    supportive = int(tone_counts.get("supportive", 0))
    critical = int(tone_counts.get("critical", 0))
    neutral = int(tone_counts.get("neutral", 0))

    if supportive > 0 and critical > 0:
        return (
            f"Outlets split in tone while covering the same {dominant_frame.lower()} thread. "
            "Compare language and source emphasis below."
        )
    if supportive > critical and supportive > neutral:
        return f"Coverage is mostly supportive in tone, led by a {dominant_frame.lower()} frame."
    if critical > supportive and critical > neutral:
        return f"Coverage is mostly critical in tone, centered on a {dominant_frame.lower()} frame."
    return f"Coverage is mostly neutral, with a {dominant_frame.lower()} frame dominating."


def story_divergence(
    frame_counts: Counter[str],
    tone_counts: Counter[str],
    total: int,
) -> tuple[float, str]:
    if total <= 1:
        return 0.0, "low"

    frame_max = max(frame_counts.values()) if frame_counts else 0
    tone_max = max(tone_counts.values()) if tone_counts else 0
    frame_split = 1.0 - (float(frame_max) / float(total)) if total > 0 else 0.0
    tone_split = 1.0 - (float(tone_max) / float(total)) if total > 0 else 0.0

    # Reward stories where both framing and tone are split across outlets,
    # not only one axis.
    balance_bonus = min(frame_split, tone_split) * 8.0
    score = max(
        0.0,
        min(100.0, ((0.62 * frame_split + 0.38 * tone_split) * 100.0) + balance_bonus),
    )
    if score >= 50.0:
        level = "high"
    elif score >= 32.0:
        level = "medium"
    else:
        level = "low"
    return round(score, 1), level


def build_stories(
    rows: list[dict[str, Any]],
    story_limit: int,
    per_story: int,
) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    max_gap_hours = 72
    min_similarity = 0.33

    ordered_rows = sorted(
        rows,
        key=lambda item: (
            item.get("article_dt") or datetime.min.replace(tzinfo=timezone.utc),
            item.get("relevance_score", 0.0),
        ),
        reverse=True,
    )

    for row in ordered_rows:
        row_terms = choose_story_terms(row)
        row_title_seed = row.get("title_terms") or parse_terms(
            str(row.get("title") or ""),
            limit=8,
        )
        row_title_terms = set(
            token
            for token in row_title_seed
            if token
        )
        row_dt = row.get("article_dt")
        row_lang = row.get("article_lang") or row.get("source_lang") or "en"
        row_site_key = str(row.get("site_key") or row.get("source_name") or "unknown")
        row_event_fp = str(row.get("event_fingerprint") or "")

        best_index = -1
        best_similarity = 0.0

        for index, cluster in enumerate(clusters):
            if cluster["lang"] != row_lang:
                continue

            cluster_dt = cluster.get("recent_dt")
            if isinstance(row_dt, datetime) and isinstance(cluster_dt, datetime):
                age_gap = abs((cluster_dt - row_dt).total_seconds()) / 3600.0
                if age_gap > max_gap_hours:
                    continue

            shared_story_terms = len(row_terms & cluster["terms"])
            shared_title_terms = len(row_title_terms & cluster["title_terms"])
            fp_match = bool(row_event_fp and row_event_fp in cluster["event_fp_counts"])
            if shared_story_terms == 0 and shared_title_terms == 0 and not fp_match:
                continue

            term_overlap = jaccard(row_terms, cluster["terms"])
            title_overlap = jaccard(row_title_terms, cluster["title_terms"])
            similarity = (0.68 * term_overlap) + (0.32 * title_overlap)
            if fp_match:
                similarity = max(similarity, 0.97)
            elif row_event_fp and row_event_fp == cluster.get("primary_event_fp"):
                similarity = max(similarity, 0.9)
            if not fp_match and (shared_story_terms + shared_title_terms) < 2 and similarity < 0.5:
                continue
            if similarity <= 0.0:
                continue
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = index

        if best_index >= 0 and best_similarity >= min_similarity:
            cluster = clusters[best_index]
            cluster["rows"].append(row)
            cluster["sources"].add(row_site_key)
            cluster["frame_counts"][row.get("frame", "mixed")] += 1
            cluster["tone_counts"][row.get("tone", "neutral")] += 1
            cluster["term_counts"].update(row_terms)
            cluster["title_term_counts"].update(row_title_terms)
            if row_event_fp:
                cluster["event_fp_counts"][row_event_fp] += 1
                cluster["primary_event_fp"] = cluster["event_fp_counts"].most_common(1)[0][0]
            cluster["terms"] = {term for term, _ in cluster["term_counts"].most_common(10)}
            cluster["title_terms"] = {
                term for term, _ in cluster["title_term_counts"].most_common(8)
            }

            if isinstance(row_dt, datetime):
                if not cluster["recent_dt"] or row_dt > cluster["recent_dt"]:
                    cluster["recent_dt"] = row_dt
                if not cluster["first_dt"] or row_dt < cluster["first_dt"]:
                    cluster["first_dt"] = row_dt

            continue

        frame = row.get("frame", "mixed")
        tone = row.get("tone", "neutral")
        clusters.append(
            {
                "lang": row_lang,
                "rows": [row],
                "sources": {row_site_key},
                "terms": set(row_terms),
                "term_counts": Counter(row_terms),
                "title_terms": set(row_title_terms),
                "title_term_counts": Counter(row_title_terms),
                "frame_counts": Counter({frame: 1}),
                "tone_counts": Counter({tone: 1}),
                "event_fp_counts": Counter({row_event_fp: 1}) if row_event_fp else Counter(),
                "primary_event_fp": row_event_fp,
                "first_dt": row_dt,
                "recent_dt": row_dt,
            }
        )

    clusters.sort(
        key=lambda cluster: (
            cluster["recent_dt"] or datetime.min.replace(tzinfo=timezone.utc),
            len(cluster["sources"]),
            len(cluster["rows"]),
        ),
        reverse=True,
    )

    stories: list[dict[str, Any]] = []
    story_id_counts: Counter[str] = Counter()
    for story_index, cluster in enumerate(clusters[:story_limit], start=1):
        rows_by_site: dict[str, dict[str, Any]] = {}
        for row in sorted(
            cluster["rows"],
            key=lambda item: (
                item.get("article_dt") or datetime.min.replace(tzinfo=timezone.utc),
                item.get("relevance_score", 0.0),
            ),
            reverse=True,
        ):
            site_key = str(row.get("site_key") or row.get("source_name") or "unknown")
            if site_key not in rows_by_site:
                rows_by_site[site_key] = row

        perspectives = []
        for site_key, row in list(rows_by_site.items())[:per_story]:
            perspective_lang = row.get("article_lang") or row.get("source_lang") or "en"
            if perspective_lang != cluster["lang"]:
                continue
            perspective_preview = build_perspective_preview(row, max_chars=200)
            perspectives.append(
                {
                    "source": row.get("site_label") or site_key,
                    "lang": perspective_lang,
                    "title": row.get("title"),
                    "url": row.get("url"),
                    "canonical_url": row.get("canonical_url"),
                    "feed_source": row.get("source_name"),
                    "published_at": row.get("published_at"),
                    "frame": row.get("frame"),
                    "frame_label": frame_label(row.get("frame", "mixed")),
                    "tone": row.get("tone"),
                    "tone_label": tone_label(row.get("tone", "neutral")),
                    "tone_score": round(to_float(row.get("tone_score")), 3),
                    "snippet": perspective_preview["short_text"],
                    "snippet_full": perspective_preview["full_text"],
                    "snippet_truncated": bool(perspective_preview["truncated"]),
                    "matched_terms": row.get("matched_terms") or [],
                }
            )

        lead = cluster["rows"][0] if cluster["rows"] else {}
        title = str(lead.get("title") or "").strip()
        key_terms = [term for term, _ in cluster["term_counts"].most_common(4)]

        if not title:
            label_terms = ", ".join(key_terms[:2]) if key_terms else "Israel"
            title = f"Israel coverage: {label_terms}"

        divergence_score, divergence_level = story_divergence(
            cluster["frame_counts"],
            cluster["tone_counts"],
            len(cluster["rows"]),
        )
        language_match_count = sum(
            1
            for item in cluster["rows"]
            if (item.get("article_lang") or item.get("source_lang") or "en") == cluster["lang"]
        )
        language_purity_pct = (
            round((float(language_match_count) * 100.0) / float(len(cluster["rows"])), 1)
            if cluster["rows"]
            else 100.0
        )
        cluster_fp = str(cluster.get("primary_event_fp") or "")
        base_story_id = f"story-{cluster_fp}" if cluster_fp else f"story-{story_index}"
        story_id_counts[base_story_id] += 1
        story_id = (
            base_story_id
            if story_id_counts[base_story_id] == 1
            else f"{base_story_id}-{story_id_counts[base_story_id]}"
        )

        stories.append(
            {
                "id": story_id,
                "event_fingerprint": cluster_fp or None,
                "lang": cluster["lang"],
                "title": title,
                "summary": build_story_summary(cluster["frame_counts"], cluster["tone_counts"]),
                "key_terms": key_terms,
                "article_count": len(cluster["rows"]),
                "source_count": len(cluster["sources"]),
                "divergence_score": divergence_score,
                "divergence_level": divergence_level,
                "language_purity_pct": language_purity_pct,
                "first_seen_at": dt_to_iso(cluster.get("first_dt")),
                "recent_at": dt_to_iso(cluster.get("recent_dt")),
                "frame_breakdown": build_distribution(
                    cluster["frame_counts"], len(cluster["rows"]), FRAME_ORDER
                ),
                "tone_breakdown": build_tone_distribution(
                    cluster["tone_counts"], len(cluster["rows"])
                ),
                "perspectives": perspectives,
            }
        )

    return stories


def build_sources(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "label": "unknown",
            "lang": "en",
            "feeds": set(),
            "count": 0,
            "relevance_total": 0.0,
            "tone_total": 0.0,
            "frame_counts": Counter(),
            "tone_counts": Counter(),
            "last_dt": None,
        }
    )

    for row in rows:
        source_key = str(row.get("site_key") or row.get("source_name") or "unknown")
        item = grouped[source_key]
        item["label"] = row.get("site_label") or source_key
        item["lang"] = row.get("article_lang") or row.get("source_lang") or "en"
        item["feeds"].add(row.get("source_name") or "unknown")
        item["count"] += 1
        item["relevance_total"] += to_float(row.get("relevance_score"))
        item["tone_total"] += to_float(row.get("tone_score"))
        item["frame_counts"][row.get("frame", "mixed")] += 1
        item["tone_counts"][row.get("tone", "neutral")] += 1

        dt_val = row.get("article_dt")
        if isinstance(dt_val, datetime):
            if item["last_dt"] is None or dt_val > item["last_dt"]:
                item["last_dt"] = dt_val

    items: list[dict[str, Any]] = []
    for source_key, item in grouped.items():
        count = int(item["count"])
        avg_tone = item["tone_total"] / count if count > 0 else 0.0

        if avg_tone >= 0.28:
            positioning = "Supportive leaning"
        elif avg_tone <= -0.28:
            positioning = "Critical leaning"
        elif avg_tone >= 0.12:
            positioning = "Slight supportive"
        elif avg_tone <= -0.12:
            positioning = "Slight critical"
        else:
            positioning = "Mostly neutral"

        dominant_frame = (
            item["frame_counts"].most_common(1)[0][0]
            if item["frame_counts"]
            else "mixed"
        )

        items.append(
            {
                "source": item["label"],
                "source_key": source_key,
                "lang": item["lang"],
                "feed_count": len(item["feeds"]),
                "relevant_count": count,
                "avg_relevance": round(item["relevance_total"] / count, 3) if count > 0 else 0.0,
                "avg_tone": round(avg_tone, 3),
                "positioning": positioning,
                "dominant_frame": dominant_frame,
                "dominant_frame_label": frame_label(dominant_frame),
                "last_published_at": dt_to_iso(item["last_dt"]),
                "tone_breakdown": build_tone_distribution(item["tone_counts"], count),
            }
        )

    items.sort(
        key=lambda entry: (
            entry["relevant_count"],
            abs(entry["avg_tone"]),
            entry["last_published_at"] or "",
        ),
        reverse=True,
    )
    return items[:limit]


def build_timeline(rows: list[dict[str, Any]], days: int) -> list[dict[str, Any]]:
    now_utc = datetime.now(timezone.utc).date()
    dates = [now_utc - timedelta(days=offset) for offset in range(days - 1, -1, -1)]

    timeline: dict[str, dict[str, Any]] = {
        day.isoformat(): {
            "date": day.isoformat(),
            "total": 0,
            "critical": 0,
            "neutral": 0,
            "supportive": 0,
            "frame_security": 0,
            "frame_diplomacy": 0,
            "frame_humanitarian": 0,
            "frame_domestic": 0,
            "frame_legal": 0,
            "frame_economy": 0,
            "frame_mixed": 0,
        }
        for day in dates
    }

    for row in rows:
        dt_val = row.get("article_dt")
        if not isinstance(dt_val, datetime):
            continue
        key = dt_val.date().isoformat()
        if key not in timeline:
            continue

        frame = row.get("frame", "mixed")
        tone = row.get("tone", "neutral")

        timeline[key]["total"] += 1
        if tone in {"critical", "neutral", "supportive"}:
            timeline[key][tone] += 1
        if frame in set(FRAME_ORDER):
            timeline[key][f"frame_{frame}"] += 1

    return [timeline[day.isoformat()] for day in dates]


SOURCE_HEALTH_RANK = {
    "down": 0,
    "stale": 1,
    "degraded": 2,
    "no_data": 3,
    "low_relevance": 4,
    "healthy": 5,
}


def _streak_from_latest(rows: list[dict[str, Any]], predicate) -> int:
    streak = 0
    for row in rows:
        if not predicate(row):
            break
        streak += 1
    return streak


def _source_health_decision(
    *,
    rows: list[dict[str, Any]],
    avg_seen: float,
    avg_ratio: float,
    feed_success_pct: float,
) -> tuple[str, str]:
    if not rows:
        return "no_data", "No source metrics in selected window."

    no_new_streak = _streak_from_latest(rows, lambda item: int(item["inserted_count"]) <= 0)
    fail_streak = _streak_from_latest(rows, lambda item: not bool(item["feed_ok"]))
    empty_streak = _streak_from_latest(rows, lambda item: int(item["entries_seen"]) <= 0)

    if fail_streak >= 2:
        return "down", f"Feed fetch failed in {fail_streak} consecutive runs."
    if no_new_streak >= 6 and avg_seen >= 4.0:
        return "stale", f"No new inserts in {no_new_streak} consecutive runs."
    if empty_streak >= 3 and avg_seen >= 5.0:
        return "degraded", f"Zero parsed entries in {empty_streak} consecutive runs."
    if feed_success_pct < 70.0:
        return "degraded", f"Feed success rate is only {feed_success_pct:.1f}%."
    if avg_seen >= 4.0 and avg_ratio < 0.03:
        return "low_relevance", "Very low Israel relevance ratio for this source."
    return "healthy", "Source is stable."


def fetch_source_health(
    *,
    days: int = 14,
    runs_per_source: int = 12,
    limit: int = 80,
) -> dict[str, Any]:
    safe_days = sanitize_days(days)
    safe_runs = max(3, min(30, int(runs_per_source)))
    safe_limit = max(1, min(500, int(limit)))

    try:
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, name, lang, enabled
                FROM sources
                WHERE enabled = TRUE
                ORDER BY name ASC;
                """
            )
            source_rows = cur.fetchall()

            try:
                cur.execute(
                    """
                    SELECT
                      ranked.source_id,
                      ranked.created_at,
                      ranked.feed_ok,
                      ranked.feed_status,
                      ranked.feed_bozo,
                      ranked.feed_error,
                      ranked.fetch_duration_ms,
                      ranked.fetched_entries,
                      ranked.entries_seen,
                      ranked.inserted_count,
                      ranked.relevant_count,
                      ranked.relevant_ratio,
                      ranked.rn
                    FROM (
                      SELECT
                        m.source_id,
                        m.created_at,
                        COALESCE(m.feed_ok, TRUE) AS feed_ok,
                        m.feed_status,
                        COALESCE(m.feed_bozo, FALSE) AS feed_bozo,
                        m.feed_error,
                        COALESCE(m.fetch_duration_ms, 0) AS fetch_duration_ms,
                        COALESCE(m.fetched_entries, 0) AS fetched_entries,
                        m.entries_seen,
                        m.inserted_count,
                        m.relevant_count,
                        m.relevant_ratio,
                        ROW_NUMBER() OVER (PARTITION BY m.source_id ORDER BY m.id DESC) AS rn
                      FROM source_ingest_metrics m
                      WHERE m.created_at >= NOW() - (%s * INTERVAL '1 day')
                    ) ranked
                    WHERE ranked.rn <= %s
                    ORDER BY ranked.source_id ASC, ranked.rn ASC;
                    """,
                    (safe_days, safe_runs),
                )
                metric_rows = cur.fetchall()
            except Exception:
                # Backward-compatible fallback for databases that were not migrated yet.
                cur.execute(
                    """
                    SELECT
                      ranked.source_id,
                      ranked.created_at,
                      TRUE AS feed_ok,
                      NULL::INT AS feed_status,
                      FALSE AS feed_bozo,
                      NULL::TEXT AS feed_error,
                      0 AS fetch_duration_ms,
                      ranked.entries_seen AS fetched_entries,
                      ranked.entries_seen,
                      ranked.inserted_count,
                      ranked.relevant_count,
                      ranked.relevant_ratio,
                      ranked.rn
                    FROM (
                      SELECT
                        m.source_id,
                        m.created_at,
                        m.entries_seen,
                        m.inserted_count,
                        m.relevant_count,
                        m.relevant_ratio,
                        ROW_NUMBER() OVER (PARTITION BY m.source_id ORDER BY m.id DESC) AS rn
                      FROM source_ingest_metrics m
                      WHERE m.created_at >= NOW() - (%s * INTERVAL '1 day')
                    ) ranked
                    WHERE ranked.rn <= %s
                    ORDER BY ranked.source_id ASC, ranked.rn ASC;
                    """,
                    (safe_days, safe_runs),
                )
                metric_rows = cur.fetchall()
    except Exception as exc:
        return {
            "available": False,
            "error": str(exc)[:300],
            "window_days": safe_days,
            "runs_per_source": safe_runs,
            "summary": {
                "total_sources": 0,
                "unhealthy_sources": 0,
                "status_counts": [],
            },
            "items": [],
        }

    metrics_by_source: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for (
        source_id,
        created_at,
        feed_ok,
        feed_status,
        feed_bozo,
        feed_error,
        fetch_duration_ms,
        fetched_entries,
        entries_seen,
        inserted_count,
        relevant_count,
        relevant_ratio,
        rn,
    ) in metric_rows:
        metrics_by_source[int(source_id)].append(
            {
                "created_at": created_at,
                "feed_ok": bool(feed_ok),
                "feed_status": int(feed_status) if feed_status is not None else None,
                "feed_bozo": bool(feed_bozo),
                "feed_error": (feed_error or "").strip() or None,
                "fetch_duration_ms": int(fetch_duration_ms or 0),
                "fetched_entries": int(fetched_entries or 0),
                "entries_seen": int(entries_seen or 0),
                "inserted_count": int(inserted_count or 0),
                "relevant_count": int(relevant_count or 0),
                "relevant_ratio": to_float(relevant_ratio),
                "rn": int(rn or 0),
            }
        )

    now_utc = datetime.now(timezone.utc)
    items: list[dict[str, Any]] = []
    status_counter: Counter[str] = Counter()

    for source_id, source_name, source_lang, enabled in source_rows:
        source_metrics = metrics_by_source.get(int(source_id), [])
        runs_observed = len(source_metrics)

        avg_seen = (
            sum(item["entries_seen"] for item in source_metrics) / float(runs_observed)
            if runs_observed > 0
            else 0.0
        )
        avg_inserted = (
            sum(item["inserted_count"] for item in source_metrics) / float(runs_observed)
            if runs_observed > 0
            else 0.0
        )
        avg_ratio = (
            sum(item["relevant_ratio"] for item in source_metrics) / float(runs_observed)
            if runs_observed > 0
            else 0.0
        )
        avg_fetch_ms = (
            sum(item["fetch_duration_ms"] for item in source_metrics) / float(runs_observed)
            if runs_observed > 0
            else 0.0
        )
        feed_success_pct = (
            (sum(1 for item in source_metrics if item["feed_ok"]) * 100.0) / float(runs_observed)
            if runs_observed > 0
            else 0.0
        )

        last_run_at = source_metrics[0]["created_at"] if source_metrics else None
        last_inserted_at = next(
            (
                item["created_at"]
                for item in source_metrics
                if int(item["inserted_count"]) > 0
            ),
            None,
        )
        no_new_streak = _streak_from_latest(
            source_metrics, lambda item: int(item["inserted_count"]) <= 0
        )
        fetch_fail_streak = _streak_from_latest(
            source_metrics, lambda item: not bool(item["feed_ok"])
        )

        status, reason = _source_health_decision(
            rows=source_metrics,
            avg_seen=avg_seen,
            avg_ratio=avg_ratio,
            feed_success_pct=feed_success_pct,
        )
        status_counter[status] += 1

        hours_since_insert = None
        if isinstance(last_inserted_at, datetime):
            hours_since_insert = round(
                max(0.0, (now_utc - last_inserted_at).total_seconds()) / 3600.0,
                1,
            )

        latest_error = next(
            (item["feed_error"] for item in source_metrics if item.get("feed_error")),
            None,
        )
        latest_status = next(
            (item["feed_status"] for item in source_metrics if item.get("feed_status")),
            None,
        )

        items.append(
            {
                "source_id": int(source_id),
                "source_name": source_name,
                "lang": source_lang,
                "enabled": bool(enabled),
                "status": status,
                "status_reason": reason,
                "runs_observed": runs_observed,
                "feed_success_pct": round(feed_success_pct, 1),
                "avg_entries_seen": round(avg_seen, 2),
                "avg_inserted": round(avg_inserted, 2),
                "avg_relevant_ratio": round(avg_ratio, 4),
                "avg_fetch_ms": round(avg_fetch_ms, 1),
                "no_new_streak": no_new_streak,
                "fetch_fail_streak": fetch_fail_streak,
                "last_run_at": dt_to_iso(last_run_at),
                "last_inserted_at": dt_to_iso(last_inserted_at),
                "hours_since_last_insert": hours_since_insert,
                "last_feed_status": int(latest_status) if latest_status is not None else None,
                "last_feed_error": latest_error,
            }
        )

    items.sort(
        key=lambda item: (
            SOURCE_HEALTH_RANK.get(item["status"], 99),
            -int(item["fetch_fail_streak"]),
            -int(item["no_new_streak"]),
            item.get("source_name") or "",
        )
    )

    status_counts = [
        {"status": status, "count": int(count)}
        for status, count in sorted(
            status_counter.items(), key=lambda pair: SOURCE_HEALTH_RANK.get(pair[0], 99)
        )
    ]
    unhealthy_sources = sum(
        count
        for status, count in status_counter.items()
        if status not in {"healthy"}
    )

    return {
        "available": True,
        "error": None,
        "window_days": safe_days,
        "runs_per_source": safe_runs,
        "summary": {
            "total_sources": len(source_rows),
            "unhealthy_sources": int(unhealthy_sources),
            "status_counts": status_counts,
        },
        "items": items[:safe_limit],
    }


def fetch_ops_summary(
    *,
    days: int = 7,
    run_limit: int = 12,
    anomaly_limit: int = 20,
) -> dict[str, Any]:
    safe_days = sanitize_days(days)
    try:
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                  id,
                  started_at,
                  ended_at,
                  status,
                  max_entries_per_source,
                  sources_configured,
                  entries_seen,
                  inserted_new,
                  relevant_flagged,
                  anomalies_count,
                  error_summary,
                  EXTRACT(EPOCH FROM (ended_at - started_at)) AS duration_sec
                FROM pipeline_runs
                ORDER BY id DESC
                LIMIT 1;
                """
            )
            latest_row = cur.fetchone()

            cur.execute(
                """
                SELECT
                  id,
                  started_at,
                  ended_at,
                  status,
                  entries_seen,
                  inserted_new,
                  relevant_flagged,
                  anomalies_count,
                  EXTRACT(EPOCH FROM (ended_at - started_at)) AS duration_sec
                FROM pipeline_runs
                ORDER BY id DESC
                LIMIT %s;
                """,
                (run_limit,),
            )
            runs_rows = cur.fetchall()

            cur.execute(
                """
                SELECT
                  COUNT(*) FILTER (WHERE status = 'success')::INT AS success_runs,
                  COUNT(*)::INT AS total_runs,
                  COALESCE(
                    AVG(EXTRACT(EPOCH FROM (ended_at - started_at)))
                    FILTER (WHERE ended_at IS NOT NULL),
                    0
                  ) AS avg_duration_sec,
                  COALESCE(
                    MAX(EXTRACT(EPOCH FROM (ended_at - started_at)))
                    FILTER (WHERE ended_at IS NOT NULL),
                    0
                  ) AS max_duration_sec,
                  COALESCE(AVG(anomalies_count), 0) AS avg_anomalies_per_run,
                  COALESCE(AVG(entries_seen), 0) AS avg_entries_seen
                FROM pipeline_runs
                WHERE started_at >= NOW() - (%s * INTERVAL '1 day');
                """,
                (safe_days,),
            )
            kpi_row = cur.fetchone()

            cur.execute(
                """
                SELECT
                  severity,
                  COUNT(*)::INT
                FROM pipeline_anomalies
                WHERE detected_at >= NOW() - (%s * INTERVAL '1 day')
                GROUP BY severity
                ORDER BY severity;
                """,
                (safe_days,),
            )
            severity_rows = cur.fetchall()

            cur.execute(
                """
                SELECT
                  COALESCE(source_name, 'unknown') AS source_name,
                  COUNT(*)::INT AS n
                FROM pipeline_anomalies
                WHERE detected_at >= NOW() - (%s * INTERVAL '1 day')
                GROUP BY source_name
                ORDER BY n DESC, source_name ASC
                LIMIT 5;
                """,
                (safe_days,),
            )
            top_sources_rows = cur.fetchall()

            cur.execute(
                """
                SELECT
                  anomaly_type,
                  COUNT(*)::INT AS n
                FROM pipeline_anomalies
                WHERE detected_at >= NOW() - (%s * INTERVAL '1 day')
                GROUP BY anomaly_type
                ORDER BY n DESC, anomaly_type ASC
                LIMIT 5;
                """,
                (safe_days,),
            )
            top_types_rows = cur.fetchall()

            cur.execute(
                """
                SELECT
                  id,
                  run_id,
                  source_name,
                  anomaly_type,
                  severity,
                  message,
                  details,
                  detected_at
                FROM pipeline_anomalies
                WHERE detected_at >= NOW() - (%s * INTERVAL '1 day')
                ORDER BY detected_at DESC
                LIMIT %s;
                """,
                (safe_days, anomaly_limit),
            )
            anomaly_rows = cur.fetchall()
    except Exception as exc:
        return {
            "available": False,
            "error": str(exc)[:300],
            "latest_run": None,
            "recent_runs": [],
            "kpis": {},
            "severity_counts": [],
            "top_anomaly_sources": [],
            "top_anomaly_types": [],
            "recent_anomalies": [],
        }

    latest_run: Optional[dict[str, Any]] = None
    if latest_row is not None:
        latest_run = {
            "id": int(latest_row[0]),
            "started_at": dt_to_iso(latest_row[1]),
            "ended_at": dt_to_iso(latest_row[2]),
            "status": latest_row[3],
            "max_entries_per_source": int(latest_row[4] or 0),
            "sources_configured": int(latest_row[5] or 0),
            "entries_seen": int(latest_row[6] or 0),
            "inserted_new": int(latest_row[7] or 0),
            "relevant_flagged": int(latest_row[8] or 0),
            "anomalies_count": int(latest_row[9] or 0),
            "error_summary": latest_row[10] or None,
            "duration_sec": round(to_float(latest_row[11]), 2),
        }

    (
        success_runs,
        total_runs,
        avg_duration_sec,
        max_duration_sec,
        avg_anomalies_per_run,
        avg_entries_seen,
    ) = kpi_row or (0, 0, 0.0, 0.0, 0.0, 0.0)
    success_rate_pct = (
        round((float(success_runs) * 100.0) / float(total_runs), 1)
        if int(total_runs or 0) > 0
        else 0.0
    )
    kpis = {
        "window_days": safe_days,
        "success_runs": int(success_runs or 0),
        "total_runs": int(total_runs or 0),
        "success_rate_pct": success_rate_pct,
        "avg_duration_sec": round(to_float(avg_duration_sec), 1),
        "max_duration_sec": round(to_float(max_duration_sec), 1),
        "avg_anomalies_per_run": round(to_float(avg_anomalies_per_run), 2),
        "avg_entries_seen": round(to_float(avg_entries_seen), 1),
    }

    recent_runs = [
        {
            "id": int(run_id),
            "started_at": dt_to_iso(started_at),
            "ended_at": dt_to_iso(ended_at),
            "status": status,
            "entries_seen": int(entries_seen or 0),
            "inserted_new": int(inserted_new or 0),
            "relevant_flagged": int(relevant_flagged or 0),
            "anomalies_count": int(anomalies_count or 0),
            "duration_sec": round(to_float(duration_sec), 2),
        }
        for (
            run_id,
            started_at,
            ended_at,
            status,
            entries_seen,
            inserted_new,
            relevant_flagged,
            anomalies_count,
            duration_sec,
        ) in runs_rows
    ]

    severity_counts = [
        {"severity": severity, "count": int(count or 0)}
        for severity, count in severity_rows
    ]
    top_anomaly_sources = [
        {"source_name": source_name or "unknown", "count": int(count or 0)}
        for source_name, count in top_sources_rows
    ]
    top_anomaly_types = [
        {"anomaly_type": anomaly_type, "count": int(count or 0)}
        for anomaly_type, count in top_types_rows
    ]

    recent_anomalies = [
        {
            "id": int(anomaly_id),
            "run_id": int(run_id),
            "source_name": source_name or "unknown",
            "anomaly_type": anomaly_type,
            "severity": severity,
            "message": message,
            "details": details or {},
            "detected_at": dt_to_iso(detected_at),
        }
        for (
            anomaly_id,
            run_id,
            source_name,
            anomaly_type,
            severity,
            message,
            details,
            detected_at,
        ) in anomaly_rows
    ]

    return {
        "available": True,
        "error": None,
        "latest_run": latest_run,
        "recent_runs": recent_runs,
        "kpis": kpis,
        "severity_counts": severity_counts,
        "top_anomaly_sources": top_anomaly_sources,
        "top_anomaly_types": top_anomaly_types,
        "recent_anomalies": recent_anomalies,
    }


def build_dashboard(
    days: int,
    lang: str,
    story_limit: int,
    per_story: int,
    source_limit: int,
) -> dict[str, Any]:
    normalized_lang = normalize_lang(lang)
    window_days = sanitize_days(days)

    meta = fetch_window_meta(window_days, normalized_lang)
    raw_rows = fetch_relevant_rows(window_days, normalized_lang)
    rows = dedupe_rows(raw_rows)

    overview = build_overview(rows, meta, window_days)
    stories = build_stories(rows, story_limit=story_limit, per_story=per_story)
    sources = build_sources(rows, limit=source_limit)
    timeline = build_timeline(rows, days=window_days)
    ops = fetch_ops_summary(days=min(14, window_days), run_limit=12, anomaly_limit=25)
    source_health = fetch_source_health(
        days=min(30, max(7, window_days)),
        runs_per_source=12,
        limit=120,
    )

    return {
        "generated_at": dt_to_iso(datetime.now(timezone.utc)),
        "lang_requested": lang,
        "lang_applied": normalized_lang or "all",
        "days": window_days,
        "overview": overview,
        "stories": stories,
        "sources": sources,
        "timeline": timeline,
        "ops": ops,
        "source_health": source_health,
    }


@app.get("/health")
def health():
    try:
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1;")
            cur.fetchone()
            cur.execute("SELECT COUNT(*) FROM israel_article_analysis;")
            analyzed = int(cur.fetchone()[0])
        return {"ok": True, "db": "up", "analyzed_rows": analyzed}
    except Exception as exc:
        return {"ok": False, "db": "down", "error": str(exc)[:300]}


@app.get("/dashboard")
def dashboard(
    days: int = Query(7, ge=1, le=90),
    lang: str = Query("all", pattern="^(all|en|he|ar)$"),
    story_limit: int = Query(8, ge=1, le=20),
    per_story: int = Query(5, ge=1, le=12),
    source_limit: int = Query(20, ge=1, le=100),
):
    return build_dashboard(
        days=days,
        lang=lang,
        story_limit=story_limit,
        per_story=per_story,
        source_limit=source_limit,
    )


@app.get("/ops/summary")
def ops_summary(
    days: int = Query(7, ge=1, le=90),
    run_limit: int = Query(12, ge=1, le=100),
    anomaly_limit: int = Query(25, ge=1, le=200),
):
    return fetch_ops_summary(days=days, run_limit=run_limit, anomaly_limit=anomaly_limit)


@app.get("/ops/source-health")
def ops_source_health(
    days: int = Query(14, ge=1, le=90),
    runs_per_source: int = Query(12, ge=3, le=30),
    limit: int = Query(120, ge=1, le=500),
):
    return fetch_source_health(
        days=days,
        runs_per_source=runs_per_source,
        limit=limit,
    )
