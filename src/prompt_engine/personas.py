"""Egyptian Arabic persona definitions for diverse prompt generation."""

import random
from typing import Dict, List


# Egyptian cities and neighborhoods for regional diversity
REGIONS = {
    "cairo": {
        "neighborhoods": ["المعادي", "مصر الجديدة", "الدقي", "المهندسين", "شبرا", "عين شمس", "مدينة نصر"],
        "dialect_markers": ["يا باشا", "يا معلم", "يا بيه"],
    },
    "alexandria": {
        "neighborhoods": ["سيدي جابر", "المنتزه", "العصافرة", "محطة الرمل"],
        "dialect_markers": ["يا سيدي", "والنبي"],
    },
    "upper_egypt": {
        "neighborhoods": ["أسيوط", "سوهاج", "الأقصر", "أسوان"],
        "dialect_markers": ["يا عم", "يا ولد"],
    },
    "delta": {
        "neighborhoods": ["المنصورة", "طنطا", "الزقازيق", "دمياط"],
        "dialect_markers": ["يا حبيبي"],
    },
    "giza": {
        "neighborhoods": ["الهرم", "فيصل", "٦ أكتوبر", "الشيخ زايد"],
        "dialect_markers": ["يا باشا", "يا كبير"],
    },
}

# Occupations with associated vocabulary
OCCUPATIONS = [
    {"title": "مهندس برمجيات", "vocab": ["كود", "سيرفر", "ديبلوي", "API", "بَج", "فيتشر"]},
    {"title": "دكتور", "vocab": ["تحاليل", "أشعة", "روشتة", "ضغط", "سكر"]},
    {"title": "سواق", "vocab": ["زحمة", "محطة", "بنزين", "فتيس", "كلاكس"]},
    {"title": "بياع", "vocab": ["عرض", "خصم", "فاتورة", "كاش", "أقساط"]},
    {"title": "طالب جامعة", "vocab": ["محاضرة", "دكتور", "سكشن", "امتحان", "مشروع"]},
    {"title": "موظف حكومة", "vocab": ["معاملة", "ختم", "توقيع", "طلب", "مدير"]},
    {"title": "ست بيت", "vocab": ["طبيخ", "غسيل", "سوق", "عيال", "مدرسة"]},
    {"title": "صنايعي", "vocab": ["معلم", "ورشة", "عدة", "صيانة", "تصليح"]},
]

# Education levels affect formality
EDUCATION_LEVELS = ["basic", "secondary", "university", "postgraduate"]

# Age groups affect speech patterns
AGE_GROUPS = [
    {"range": "18-25", "label": "شاب/شابة", "traits": ["uses_slang", "code_switches", "fast_speech"]},
    {"range": "26-40", "label": "متوسط العمر", "traits": ["mixed_formality", "some_code_switching"]},
    {"range": "41-60", "label": "كبير", "traits": ["more_formal", "less_code_switching", "proverbs"]},
    {"range": "60+", "label": "كبير في السن", "traits": ["formal", "traditional_expressions", "slow_speech"]},
]

GENDERS = ["male", "female"]


def generate_persona() -> Dict:
    """
    Generate a random Egyptian persona with demographic attributes.
    Used to condition prompt generation for diversity.
    """
    region_key = random.choice(list(REGIONS.keys()))
    region = REGIONS[region_key]
    age_group = random.choice(AGE_GROUPS)
    occupation = random.choice(OCCUPATIONS)
    gender = random.choice(GENDERS)
    education = random.choice(EDUCATION_LEVELS)

    # Determine formality level based on age and education
    if "formal" in age_group["traits"] or education == "postgraduate":
        formality = "formal"
    elif "uses_slang" in age_group["traits"]:
        formality = "very_informal"
    else:
        formality = "informal"

    return {
        "region": region_key,
        "neighborhood": random.choice(region["neighborhoods"]),
        "age_group": age_group["range"],
        "age_label": age_group["label"],
        "gender": gender,
        "occupation": occupation["title"],
        "occupation_vocab": occupation["vocab"],
        "education": education,
        "formality": formality,
        "dialect_markers": region["dialect_markers"],
        "traits": age_group["traits"],
    }


def get_persona_summary(persona: Dict) -> str:
    """Human-readable persona description."""
    return (
        f"{persona['age_label']} ({persona['gender']}) من {persona['neighborhood']}، "
        f"{persona['occupation']}، مستوى {persona['formality']}"
    )
