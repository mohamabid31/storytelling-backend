"""Language-support settings, independent of chronological age.

These are descriptive generation settings, not assessed reading ages or a
validated phonics progression. The legacy age-based path remains the default.
"""
from typing import Literal

ReadingLevel = Literal["auto", "starting_out", "building_confidence", "growing_fluency", "stretching_skills"]

LEVELS = {
    "starting_out": {
        "label": "Starting out", "band": "3-5 years old",
        "language": "Use familiar, concrete words and very short sentences, usually 5–8 words. Keep one clear idea per sentence. Avoid idioms, dense descriptions and complex clauses. Use short paragraphs and a coherent plot.",
        "lengths": {"short": (60, 90), "medium": (120, 180), "long": (220, 300)},
    },
    "building_confidence": {
        "label": "Building confidence", "band": "6-9 years old",
        "language": "Use mostly familiar vocabulary and straightforward sentences, usually 8–12 words. Introduce only a few new words with clear context. Keep paragraphs short and sequence events clearly.",
        "lengths": {"short": (120, 180), "medium": (250, 350), "long": (450, 600)},
    },
    "growing_fluency": {
        "label": "Growing fluency", "band": "10-13 years old",
        "language": "Use varied sentences, usually 10–18 words, accessible descriptive vocabulary and some dialogue. Explain less familiar words through context. Keep the narrative easy to follow while allowing inference.",
        "lengths": {"short": (200, 300), "medium": (450, 600), "long": (750, 900)},
    },
    "stretching_skills": {
        "label": "Stretching skills", "band": "14+ years old",
        "language": "Use richer vocabulary, varied sentence structures and layered descriptions. Support unfamiliar concepts with context. Keep the writing clear rather than making it difficult for its own sake.",
        "lengths": {"short": (300, 450), "medium": (650, 850), "long": (1000, 1250)},
    },
}


def language_guidance(age_group: str, reading_level: str = "auto") -> str:
    if reading_level == "auto":
        return ""
    level = LEVELS[reading_level]
    return (
        f"Reader chronological age group: {age_group}. "
        f"Selected language-support setting: {level['label']}. {level['language']} "
        "Use the chronological age group for suitable themes, emotional tone and interests; "
        "use the language-support setting for vocabulary, sentence complexity and question wording. "
        "Simpler language does not mean younger interests or less ability to think. "
        "For older readers, avoid babyish framing, nursery-style plots or patronising praise. "
        "For younger readers, a stronger language setting must not introduce older or adult themes. "
        "Do not mention the reading setting, a reading age or a diagnosis in the story or questions. "
        "Do not claim that the complete story is strictly decodable."
    )


def story_length_guidance(length: str, reading_level: str = "auto") -> str:
    if reading_level == "auto":
        return ""
    bounds = LEVELS[reading_level]["lengths"].get(length.lower())
    if not bounds:
        return ""
    return f"Aim for {bounds[0]}–{bounds[1]} words for this {length.lower()} story. Sentence simplicity must remain consistent throughout."


def vocabulary_band(age_group: str, reading_level: str = "auto") -> str:
    return age_group if reading_level == "auto" else LEVELS[reading_level]["band"]
