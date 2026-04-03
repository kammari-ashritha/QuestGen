"""
Verification Engine
===================
Provides batch verification of questions and the "Syllabus Safe" badge logic.
"""

from .preprocessor import build_syllabus_lexicon
from .question_gen import verify_question_against_lexicon


def batch_verify_questions(questions: list, lexicon: set) -> list:
    """
    Takes a list of question dicts and re-verifies all of them.
    Adds/updates the 'is_syllabus_safe' and 'safety_score' fields.
    """
    verified = []
    for q in questions:
        result = verify_question_against_lexicon(q["question"], lexicon)
        q["verification"] = result
        q["is_syllabus_safe"] = result["is_safe"]
        q["safety_score"] = result["safety_score"]
        verified.append(q)
    return verified


def get_badge(safety_score: float) -> dict:
    """
    Returns badge metadata based on safety score.
    
    100%   → 🟢 "SYLLABUS SAFE"      (green)
    80-99% → 🟡 "MOSTLY SAFE"        (yellow)
    60-79% → 🟠 "REVIEW NEEDED"      (orange)
    <60%   → 🔴 "FLAGGED"            (red)
    """
    if safety_score == 100.0:
        return {
            "label": "✅ SYLLABUS SAFE",
            "color": "#00C851",
            "description": "All words verified against syllabus. 0% hallucination.",
            "level": "safe"
        }
    elif safety_score >= 80:
        return {
            "label": "🟡 MOSTLY SAFE",
            "color": "#FFD700",
            "description": "Minor words outside syllabus. Acceptable.",
            "level": "mostly_safe"
        }
    elif safety_score >= 60:
        return {
            "label": "🟠 REVIEW NEEDED",
            "color": "#FF8C00",
            "description": "Some words not in syllabus. Manual review recommended.",
            "level": "review"
        }
    else:
        return {
            "label": "🔴 FLAGGED",
            "color": "#FF4444",
            "description": "Many words outside syllabus. Question may be unreliable.",
            "level": "flagged"
        }