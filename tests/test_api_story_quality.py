from datetime import datetime, timedelta, timezone

import pytest

api_main = pytest.importorskip("api.main")
build_event_fingerprint = api_main.build_event_fingerprint
build_perspective_preview = api_main.build_perspective_preview
build_stories = api_main.build_stories
canonicalize_url = api_main.canonicalize_url
detect_content_lang = api_main.detect_content_lang
dedupe_rows = api_main.dedupe_rows
normalize_title = api_main.normalize_title
story_divergence = api_main.story_divergence


def make_row(
    *,
    url: str,
    title: str,
    summary: str,
    site_domain: str,
    source_name: str,
    source_lang: str = "en",
    article_lang: str | None = None,
    wire_service: str = "",
    event_fingerprint: str | None = None,
    content_terms: list[str] | None = None,
    dt: datetime,
    story_terms: list[str],
    title_terms: list[str],
    frame: str = "diplomacy",
) -> dict:
    effective_lang = article_lang or source_lang
    return {
        "raw_id": 1,
        "title": title,
        "url": url,
        "canonical_url": canonicalize_url(url),
        "summary": summary,
        "article_dt": dt,
        "published_at": dt.isoformat(),
        "source_id": 1,
        "source_name": source_name,
        "source_lang": source_lang,
        "article_lang": effective_lang,
        "site_domain": site_domain,
        "site_key": f"{site_domain}|{effective_lang}",
        "site_label": site_domain,
        "normalized_title": normalize_title(title),
        "title_terms": title_terms,
        "story_terms": story_terms,
        "content_terms": content_terms or story_terms,
        "wire_service": wire_service,
        "event_fingerprint": event_fingerprint,
        "relevance_score": 3.2,
        "matched_terms": ["israel", "iran"],
        "frame": frame,
        "tone": "neutral",
        "tone_score": 0.0,
        "top_terms": story_terms,
        "snippet": summary,
    }


def test_canonicalize_url_removes_tracking_and_www():
    url = "https://www.france24.com/en/article-x/?utm_source=feed&fbclid=abc&id=77"
    out = canonicalize_url(url)
    assert out == "https://france24.com/en/article-x?id=77"


def test_dedupe_rows_removes_feed_duplicates_same_url_and_title():
    now = datetime.now(timezone.utc)
    rows = [
        make_row(
            url="https://www.france24.com/en/a/b?utm_source=rss",
            title="Trump says Iran deal possible",
            summary="Netanyahu says a good deal is possible.",
            site_domain="france24.com",
            source_name="france24_world",
            dt=now,
            story_terms=["trump", "iran", "deal", "netanyahu"],
            title_terms=["trump", "iran", "deal"],
        ),
        make_row(
            url="http://france24.com/en/a/b",
            title="Trump says Iran deal possible",
            summary="Netanyahu says a good deal is possible.",
            site_domain="france24.com",
            source_name="france24_all_en",
            dt=now - timedelta(minutes=10),
            story_terms=["trump", "iran", "deal", "netanyahu"],
            title_terms=["trump", "iran", "deal"],
        ),
    ]

    deduped = dedupe_rows(rows)
    assert len(deduped) == 1


def test_dedupe_rows_collapses_wire_syndication_across_sites():
    now = datetime.now(timezone.utc)
    rows = [
        make_row(
            url="https://site-a.com/news/israel-iran-talks",
            title="Israel says Iran talks continue after White House meeting",
            summary="(Reuters) Officials said diplomatic channels remain open after discussions.",
            site_domain="site-a.com",
            source_name="site_a_en",
            source_lang="en",
            wire_service="reuters",
            dt=now,
            story_terms=["israel", "iran", "talks", "white", "house", "diplomatic"],
            title_terms=["israel", "iran", "talks", "white", "house"],
        ),
        make_row(
            url="https://site-b.com/world/israel-iran-talks-copy",
            title="Israel says Iran talks continue after White House meeting",
            summary="Reuters reports diplomatic channels remain open after discussions.",
            site_domain="site-b.com",
            source_name="site_b_en",
            source_lang="en",
            wire_service="reuters",
            dt=now - timedelta(minutes=20),
            story_terms=["israel", "iran", "talks", "white", "house", "diplomatic"],
            title_terms=["israel", "iran", "talks", "white", "house"],
        ),
    ]

    deduped = dedupe_rows(rows)
    assert len(deduped) == 1


def test_dedupe_rows_keeps_distinct_non_wire_treatments():
    now = datetime.now(timezone.utc)
    rows = [
        make_row(
            url="https://site-a.com/news/israel-parliament-vote",
            title="Israel coalition faces key parliament vote",
            summary="Coverage focused on coalition survival and domestic negotiations.",
            site_domain="site-a.com",
            source_name="site_a_en",
            source_lang="en",
            dt=now,
            story_terms=["israel", "coalition", "parliament", "vote", "domestic", "negotiations"],
            title_terms=["coalition", "parliament", "vote"],
        ),
        make_row(
            url="https://site-b.com/world/israel-parliament-vote-analysis",
            title="Israel coalition faces key parliament vote",
            summary="Analysis emphasized protests, court tension, and economic uncertainty.",
            site_domain="site-b.com",
            source_name="site_b_en",
            source_lang="en",
            dt=now - timedelta(minutes=35),
            story_terms=["israel", "protests", "court", "tension", "economy", "uncertainty"],
            title_terms=["coalition", "parliament", "vote"],
        ),
    ]

    deduped = dedupe_rows(rows)
    assert len(deduped) == 2


def test_build_stories_keeps_distinct_events_apart():
    now = datetime.now(timezone.utc)
    rows = [
        make_row(
            url="https://france24.com/en/iran-story",
            title="Trump says good deal with Iran possible, Netanyahu says",
            summary="Meeting focused on Iran and potential agreement terms.",
            site_domain="france24.com",
            source_name="france24_world",
            dt=now,
            story_terms=["trump", "iran", "deal", "netanyahu"],
            title_terms=["trump", "iran", "deal"],
            frame="diplomacy",
        ),
        make_row(
            url="https://timesofisrael.com/iran-story",
            title="Netanyahu says Trump sees room for Iran deal",
            summary="The meeting discussed sanctions and diplomacy toward Iran.",
            site_domain="timesofisrael.com",
            source_name="timesofisrael_en",
            dt=now - timedelta(hours=2),
            story_terms=["netanyahu", "trump", "iran", "deal"],
            title_terms=["netanyahu", "trump", "iran"],
            frame="diplomacy",
        ),
        make_row(
            url="https://bbc.co.uk/news/world-middle-east-gaza-aid",
            title="Aid convoys enter Gaza as crossings reopen",
            summary="Humanitarian supplies reached hospitals in Gaza.",
            site_domain="bbc.co.uk",
            source_name="bbc_middle_east",
            dt=now - timedelta(hours=1),
            story_terms=["gaza", "aid", "crossings", "hospitals"],
            title_terms=["gaza", "aid", "crossings"],
            frame="humanitarian",
        ),
    ]

    stories = build_stories(rows, story_limit=8, per_story=5)

    assert len(stories) >= 2
    assert any(story["source_count"] == 2 and "iran" in story["key_terms"] for story in stories)
    assert any("gaza" in story["key_terms"] for story in stories)


def test_story_divergence_high_when_frames_split():
    score, level = story_divergence(
        {"security": 2, "diplomacy": 2},
        {"neutral": 2, "critical": 2},
        total=4,
    )

    assert score > 50
    assert level == "high"


def test_story_divergence_low_when_aligned():
    score, level = story_divergence(
        {"security": 4},
        {"neutral": 4},
        total=4,
    )

    assert score < 20
    assert level == "low"


def test_build_stories_never_mixes_languages_in_one_cluster():
    now = datetime.now(timezone.utc)
    rows = [
        make_row(
            url="https://france24.com/en/israel-iran-talks",
            title="Israel and Iran diplomacy signals shift",
            summary="Officials discuss the next diplomatic steps.",
            site_domain="france24.com",
            source_name="france24_en",
            source_lang="en",
            article_lang="en",
            dt=now,
            story_terms=["israel", "iran", "diplomacy", "talks"],
            title_terms=["israel", "iran", "diplomacy"],
            frame="diplomacy",
        ),
        make_row(
            url="https://example-hebrew.com/israel-iran-talks",
            title="ישראל ואיראן בשיחות דיפלומטיות",
            summary="גורמים מדיניים דנו בצעדים הבאים.",
            site_domain="example-hebrew.com",
            source_name="example_he",
            source_lang="he",
            article_lang="he",
            dt=now - timedelta(minutes=30),
            story_terms=["ישראל", "איראן", "שיחות", "דיפלומטיות"],
            title_terms=["ישראל", "איראן", "שיחות"],
            frame="diplomacy",
        ),
    ]

    stories = build_stories(rows, story_limit=8, per_story=5)

    assert len(stories) == 2
    assert sorted(story["lang"] for story in stories) == ["en", "he"]
    for story in stories:
        assert story["language_purity_pct"] == 100.0
        assert all(perspective["lang"] == story["lang"] for perspective in story["perspectives"])


def test_detect_content_lang_prefers_script_over_feed_default():
    assert detect_content_lang("ישראל במוקד", "דיווח על המצב", fallback="en") == "he"
    assert detect_content_lang("تطورات في إسرائيل", "تغطية إخبارية عاجلة", fallback="en") == "ar"
    assert (
        detect_content_lang(
            "Israel updates",
            "Latest coverage from multiple outlets",
            fallback="he",
        )
        == "en"
    )


def test_build_stories_does_not_merge_on_single_weak_overlap():
    now = datetime.now(timezone.utc)
    rows = [
        make_row(
            url="https://news-a.com/en/story-1",
            title="Israel discusses aid corridor in Gaza",
            summary="Talks focused on logistics and hospitals.",
            site_domain="news-a.com",
            source_name="news_a_en",
            source_lang="en",
            article_lang="en",
            dt=now,
            story_terms=["israel", "gaza", "aid", "corridor", "hospitals"],
            title_terms=["gaza", "aid", "corridor"],
            frame="humanitarian",
        ),
        make_row(
            url="https://news-b.com/en/story-2",
            title="US envoy discusses sanctions and Iran diplomacy",
            summary="Diplomatic channels remain open as officials meet.",
            site_domain="news-b.com",
            source_name="news_b_en",
            source_lang="en",
            article_lang="en",
            dt=now - timedelta(minutes=20),
            story_terms=["israel", "iran", "sanctions", "diplomacy", "envoy"],
            title_terms=["iran", "sanctions", "diplomacy"],
            frame="diplomacy",
        ),
    ]

    stories = build_stories(rows, story_limit=8, per_story=5)

    assert len(stories) == 2


def test_event_fingerprint_stabilizes_cluster_assignment():
    now = datetime.now(timezone.utc)
    shared_fp = build_event_fingerprint(
        lang="en",
        frame="diplomacy",
        article_dt=now,
        normalized_title="netanyahu and trump discuss iran terms",
        title_terms=["netanyahu", "trump", "iran", "terms"],
        story_terms=["netanyahu", "trump", "iran", "terms", "white", "house"],
    )
    rows = [
        make_row(
            url="https://source-a.com/world/story-a",
            title="Netanyahu and Trump discuss Iran terms at White House",
            summary="Diplomatic meeting focused on sanctions and possible deal design.",
            site_domain="source-a.com",
            source_name="source_a_en",
            source_lang="en",
            event_fingerprint=shared_fp,
            dt=now,
            story_terms=["netanyahu", "trump", "iran", "terms", "sanctions", "deal"],
            title_terms=["netanyahu", "trump", "iran", "terms"],
            frame="diplomacy",
        ),
        make_row(
            url="https://source-b.com/world/story-b",
            title="Washington meeting explores Tehran framework and conditions",
            summary="Officials said channels remain open after strategic talks.",
            site_domain="source-b.com",
            source_name="source_b_en",
            source_lang="en",
            event_fingerprint=shared_fp,
            dt=now - timedelta(hours=2),
            story_terms=["washington", "tehran", "framework", "conditions", "strategic", "talks"],
            title_terms=["washington", "tehran", "framework", "conditions"],
            frame="diplomacy",
        ),
    ]

    stories = build_stories(rows, story_limit=8, per_story=5)

    assert len(stories) == 1
    assert stories[0]["source_count"] == 2
    assert stories[0]["event_fingerprint"] == shared_fp


def test_build_stories_orders_newest_cluster_first():
    now = datetime.now(timezone.utc)
    rows = [
        make_row(
            url="https://old-a.com/en/old-1",
            title="Older Iran diplomacy angle",
            summary="Older story with multiple sources should not outrank fresher story.",
            site_domain="old-a.com",
            source_name="old_a_en",
            source_lang="en",
            dt=now - timedelta(hours=10),
            story_terms=["iran", "diplomacy", "talks", "older"],
            title_terms=["iran", "diplomacy", "older"],
            frame="diplomacy",
        ),
        make_row(
            url="https://old-b.com/en/old-2",
            title="Older Iran diplomacy angle",
            summary="Matching old event from second outlet.",
            site_domain="old-b.com",
            source_name="old_b_en",
            source_lang="en",
            dt=now - timedelta(hours=11),
            story_terms=["iran", "diplomacy", "talks", "older"],
            title_terms=["iran", "diplomacy", "older"],
            frame="diplomacy",
        ),
        make_row(
            url="https://new-a.com/en/new-1",
            title="Fresh Gaza aid update",
            summary="New humanitarian update should appear first.",
            site_domain="new-a.com",
            source_name="new_a_en",
            source_lang="en",
            dt=now - timedelta(minutes=20),
            story_terms=["gaza", "aid", "humanitarian", "crossing"],
            title_terms=["gaza", "aid", "humanitarian"],
            frame="humanitarian",
        ),
    ]

    stories = build_stories(rows, story_limit=8, per_story=5)

    assert len(stories) >= 2
    assert stories[0]["recent_at"] >= stories[1]["recent_at"]
    assert "fresh gaza aid update" in stories[0]["title"].lower()


def test_build_perspective_preview_drops_title_duplicates():
    row = {
        "title": "Netanyahu says Trump sees room for Iran deal",
        "summary": "Netanyahu says Trump sees room for Iran deal",
        "snippet": "Netanyahu says Trump sees room for Iran deal",
    }

    preview = build_perspective_preview(row, max_chars=120)
    assert preview["short_text"] == ""
    assert preview["full_text"] == ""
    assert preview["truncated"] is False


def test_build_perspective_preview_avoids_double_ellipsis_when_truncated():
    row = {
        "title": "Gaza update",
        "summary": (
            "The Civil Defence in Gaza said around 8,000 bodies remain under rubble.... "
            "Teams continue rescue operations with limited resources across affected areas."
        ),
        "snippet": "",
    }

    preview = build_perspective_preview(row, max_chars=90)
    assert preview["truncated"] is True
    assert str(preview["short_text"]).endswith("...")
    assert not str(preview["short_text"]).endswith("....")


def test_build_stories_marks_truncated_perspective_with_full_text():
    now = datetime.now(timezone.utc)
    long_summary = (
        "Submitted by Mera Aladam. Palestinian children climb through rubble in Gaza. "
        "Civil defence teams say conditions are difficult with limited resources. "
        "Thousands remain missing and recovery operations continue throughout the day."
    )
    rows = [
        make_row(
            url="https://middleeasteye.net/story-1",
            title="Gaza bodies remain under rubble, Civil Defence says",
            summary=long_summary,
            site_domain="middleeasteye.net",
            source_name="middleeasteye_en",
            source_lang="en",
            dt=now,
            story_terms=["gaza", "rubble", "civil", "defence", "missing"],
            title_terms=["gaza", "rubble", "civil", "defence"],
            frame="humanitarian",
        )
    ]

    stories = build_stories(rows, story_limit=4, per_story=3)
    perspective = stories[0]["perspectives"][0]

    assert perspective["snippet_truncated"] is True
    assert len(perspective["snippet_full"]) > len(perspective["snippet"])
