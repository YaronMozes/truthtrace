from ingestor.israel_analysis_utils import (
    choose_final_tone,
    classify_frame,
    classify_tone,
    detect_israel_relevance,
    normalize_tone_label,
    tone_score_from_confidence,
)


def test_detect_relevance_english_positive():
    relevant, score, matched = detect_israel_relevance(
        "Israel says ceasefire talks continue",
        "Officials discussed Gaza hostages and mediation channels.",
        "en",
    )

    assert relevant is True
    assert score > 2.0
    assert matched


def test_detect_relevance_hebrew_positive():
    relevant, score, matched = detect_israel_relevance(
        "ישראל דנה בהסכם חדש",
        "דיון על עזה והקבינט המדיני",
        "he",
    )

    assert relevant is True
    assert score > 2.0
    assert matched


def test_detect_relevance_negative():
    relevant, score, matched = detect_israel_relevance(
        "Brazil inflation update",
        "Central bank adjusted rates and market outlook.",
        "en",
    )

    assert relevant is False
    assert score < 2.2
    assert matched == []


def test_classify_frame_diplomacy():
    frame, scores = classify_frame(
        "Ceasefire talks resume at UN summit",
        "Mediators push for an agreement and truce between parties.",
        "en",
    )

    assert frame == "diplomacy"
    assert scores["diplomacy"] >= scores["security"]


def test_classify_tone_critical():
    tone, tone_score = classify_tone(
        "Report alleges war crime during bombardment",
        "The article describes occupation and siege claims.",
        "en",
    )

    assert tone == "critical"
    assert tone_score <= -0.25


def test_classify_tone_supportive():
    tone, tone_score = classify_tone(
        "Army says operation is self-defense and hostage rescue effort",
        "Officials called it a defensive security operation against terror infrastructure.",
        "en",
    )

    assert tone == "supportive"
    assert tone_score >= 0.16


def test_classify_tone_supportive_security_narrative_example():
    title = (
        "IDF, guided by Shin Bet, apprehended an aide to the terrorist "
        "who committed a shooting attack"
    )
    summary = (
        "The shooting attack in Al Funduq left three Israelis murdered and eight wounded. "
        "The captured terrorist was previously a senior figure in a terror network and "
        "involved in financing acts of terror in Israel."
    )
    tone, tone_score = classify_tone(title, summary, "en")

    assert tone == "supportive"
    assert tone_score >= 0.16


def test_classify_tone_negated_critical_phrase_not_marked_critical():
    tone, tone_score = classify_tone(
        "Minister says claims of genocide are not supported",
        "Officials deny allegations and reject the war crime accusation.",
        "en",
    )

    assert tone != "critical"
    assert tone_score > -0.16


def test_classify_tone_no_substring_negation_false_flip():
    tone, tone_score = classify_tone(
        "Israel expands annexation steps in West Bank",
        "Analysts describe annexation as a legal and political turning point.",
        "en",
    )

    assert tone == "critical"
    assert tone_score <= -0.16


def test_classify_tone_no_longer_occupation_stays_critical():
    tone, tone_score = classify_tone(
        "Israeli occupation is no longer temporary, report says",
        "Experts describe the occupation as permanent and expanding.",
        "en",
    )

    assert tone == "critical"
    assert tone_score <= -0.16


def test_normalize_tone_label_aliases():
    assert normalize_tone_label("LABEL_0") == "critical"
    assert normalize_tone_label("LABEL_1") == "neutral"
    assert normalize_tone_label("LABEL_2") == "supportive"
    assert normalize_tone_label("positive") == "supportive"
    assert normalize_tone_label("negative") == "critical"


def test_tone_score_from_confidence_signed():
    assert tone_score_from_confidence("supportive", 0.9) == 0.9
    assert tone_score_from_confidence("critical", 0.9) == -0.9
    assert tone_score_from_confidence("neutral", 0.9) == 0.0


def test_choose_final_tone_uses_model_when_confident():
    tone, score, source = choose_final_tone(
        rule_tone="neutral",
        rule_score=0.0,
        model_label="critical",
        model_confidence=0.88,
        model_margin=0.3,
        min_confidence=0.62,
        min_margin=0.08,
    )
    assert tone == "critical"
    assert score == -0.88
    assert source == "model"


def test_choose_final_tone_keeps_neutral_rule_when_not_strong_enough():
    tone, score, source = choose_final_tone(
        rule_tone="neutral",
        rule_score=0.0,
        model_label="critical",
        model_confidence=0.8,
        model_margin=0.2,
        min_confidence=0.62,
        min_margin=0.08,
    )
    assert tone == "neutral"
    assert score == 0.0
    assert source == "rule"


def test_choose_final_tone_keeps_rule_on_polarity_flip_without_very_high_confidence():
    tone, score, source = choose_final_tone(
        rule_tone="supportive",
        rule_score=0.41,
        model_label="critical",
        model_confidence=0.88,
        model_margin=0.24,
        min_confidence=0.62,
        min_margin=0.08,
    )
    assert tone == "supportive"
    assert score == 0.41
    assert source == "rule"


def test_choose_final_tone_allows_supportive_override_from_neutral_with_moderately_high_confidence():
    tone, score, source = choose_final_tone(
        rule_tone="neutral",
        rule_score=0.0,
        model_label="supportive",
        model_confidence=0.82,
        model_margin=0.21,
        min_confidence=0.76,
        min_margin=0.18,
    )
    assert tone == "supportive"
    assert score == 0.82
    assert source == "model"


def test_choose_final_tone_allows_polarity_flip_with_very_high_confidence():
    tone, score, source = choose_final_tone(
        rule_tone="supportive",
        rule_score=0.41,
        model_label="critical",
        model_confidence=0.95,
        model_margin=0.42,
        min_confidence=0.62,
        min_margin=0.08,
    )
    assert tone == "critical"
    assert score == -0.95
    assert source == "model"


def test_choose_final_tone_falls_back_to_rule():
    tone, score, source = choose_final_tone(
        rule_tone="supportive",
        rule_score=0.34,
        model_label="critical",
        model_confidence=0.55,
        model_margin=0.02,
        min_confidence=0.62,
        min_margin=0.08,
    )
    assert tone == "supportive"
    assert score == 0.34
    assert source == "rule"
