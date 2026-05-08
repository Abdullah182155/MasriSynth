"""Egyptian Arabic scenario templates with a Grammar-Aware Engine."""

import random
from typing import List, Dict, Callable, Any

# ============================================================
# GRAMMAR-AWARE CONTEXT ENGINE
# ============================================================

class GrammarContext:
    """Tracks selected slots and persona to ensure grammatical agreement."""
    def __init__(self, persona: Dict[str, Any]):
        self.persona = persona
        self.selections = {}

    def pick(self, category: str) -> str:
        """Picks a random item from a category and stores it for agreement."""
        if category not in self.selections:
            if category not in SLOT_FILLERS:
                return f"{{UNKNOWN_SLOT:{category}}}"
            choice = random.choice(SLOT_FILLERS[category])
            self.selections[category] = choice
        
        choice = self.selections[category]
        return choice["word"] if isinstance(choice, dict) else choice

    def dem(self, category: str) -> str:
        """Returns demonstrative (ده/دي) matching the gender of the picked item."""
        choice = self.selections.get(category)
        if choice and isinstance(choice, dict) and choice.get("gender") == "f":
            return "دي"
        return "ده"

    def is_f(self, category: str) -> bool:
        """Checks if a previously picked category item is feminine."""
        choice = self.selections.get(category)
        return choice and isinstance(choice, dict) and choice.get("gender") == "f"

    def speaker_verb(self, m_form: str, f_form: str) -> str:
        """Selects verb form based on the speaker's (persona's) gender."""
        if self.persona.get("gender") == "Female":
            return f_form
        return m_form


# ============================================================
# SLOT FILLERS — Grammatically tagged vocabulary
# ============================================================

SLOT_FILLERS = {
    "name": ["أحمد", "محمد", "سارة", "نور", "محمود", "ياسمين", "عمر", "طارق", "مصطفى", "مي"],
    "person": [
        {"word": "المدير", "gender": "m"},
        {"word": "الباشمهندس", "gender": "m"},
        {"word": "الأستاذة سارة", "gender": "f"},
        {"word": "الحاج محمود", "gender": "m"},
        {"word": "الدكتور", "gender": "m"}
    ],
    "place": ["ميدان التحرير", "المعادي", "مصر الجديدة", "المهندسين", "رمسيس", "العتبة"],
    
    # Split food types to avoid "Quarter kilo of sandwich"
    "food_count": ["شاورما", "حواوشي", "كريب", "بيتزا"],
    "food_weight": ["كبدة", "سجق", "كفتة", "كباب"],
    "food_plate": ["كشري", "فول", "طعمية"],
    
    "drink": ["شاي", "قهوة مظبوط", "مية معدنية", "بيبسي", "عصير قصب", "عناب"],
    "ingredient": ["شطة", "طحينة", "بصل", "طماطم", "توم"],
    
    "qty_count": ["اتنين", "تلاتة", "أربعة", "خمسة", "طلبين"],
    "qty_weight": ["نص كيلو", "ربع كيلو", "كيلو", "تمن كيلو"],
    
    "item": [
        {"word": "القميص", "gender": "m"},
        {"word": "البنطلون", "gender": "m"},
        {"word": "الجاكيت", "gender": "m"},
        {"word": "اللاب توب", "gender": "m"},
        {"word": "الكوتشي", "gender": "m"},
        {"word": "الشنطة", "gender": "f"},
        {"word": "الساعة", "gender": "f"},
        {"word": "النضارة", "gender": "f"}
    ],
    "color": ["أسود", "أبيض", "كحلي", "أحمر", "بيج"],
    "size": ["ميديم", "لارج", "سمول", "إكس لارج"],
    "work_item": ["report", "file", "project", "presentation", "task", "ملف", "شغل"],
    "street": ["شارع فيصل", "شارع الهرم", "شارع جامعة الدول", "كورنيش النيل"],
    "landmark": ["الجامع", "الكوبري", "البنزينة", "الصيدلية", "المدرسة", "الكشك"],
}

# ============================================================
# SCENARIO TEMPLATES (Grammar-Aware Lambdas)
# ============================================================

SCENARIOS: Dict[str, List[Callable[[GrammarContext], str]]] = {
    "phone_call": [
        lambda c: f"ألو، أيوه يا {c.pick('name')}، إنت فين يابني؟",
        lambda c: f"يا باشا إزيك، {c.speaker_verb('عامل', 'عاملة')} إيه؟ فينك من زمان؟",
        lambda c: f"معلش الموبايل كان هيفصل شحن، كنت بتقول إيه؟",
        lambda c: f"ألو، الشبكة وحشة أوي عندي، {c.speaker_verb('سامعني', 'سامعاني')} كده؟",
        lambda c: f"طب بقولك إيه، هكلمك كمان شوية عشان {c.speaker_verb('مشغول', 'مشغولة')}.",
        lambda c: f"يا سيدي ولا يزعل، حقك عليا أنا.",
        lambda c: f"الرقم ده بيرن عليا من الصبح، متعرفش مين؟",
        lambda c: f"ألو، أيوه يا {c.pick('person')}، الأخبار إيه؟",
    ],
    "ordering_food": [
        lambda c: f"لو سمحت، {c.speaker_verb('عايز', 'عايزة')} {c.pick('qty_count')} {c.pick('food_count')} بس من غير {c.pick('ingredient')}.",
        lambda c: f"يا معلم، نزلي {c.pick('qty_weight')} {c.pick('food_weight')} ويكونوا سخنين.",
        lambda c: f"هاتلي اتنين {c.pick('food_plate')} و {c.pick('drink')} ساقع معاك.",
        lambda c: f"بقولك إيه، الأكل اتأخر أوي، هو الأوردر لسه قدامه كتير؟",
        lambda c: f"الحساب كام كده؟ لا ده غالي أوي بصراحة.",
        lambda c: f"ممكن تجيبلي المنيو لو سمحت؟",
        lambda c: f"{c.speaker_verb('عايز', 'عايزة')} الأوردر ده تيك أواي، وكتّر الـ {c.pick('ingredient')} والنبي.",
        lambda c: f"الأكل ده حراق أوي يا جماعة، مفيش {c.pick('drink')}؟",
    ],
    "directions": [
        lambda c: f"بقولك إيه يا غالي، أروح {c.pick('place')} منين؟",
        lambda c: f"لو سمحت، أقرب محطة مترو فين من هنا؟",
        lambda c: f"أركب إيه من هنا يوديني {c.pick('place')}؟",
        lambda c: f"خد أول يمين بعد {c.pick('landmark')} هتلاقيه في وشك على طول.",
        lambda c: f"يا ترى الشارع ده بيطلع على {c.pick('street')}؟",
        lambda c: f"المشوار ده هياخد كام دقيقة بالعربية في الزحمة دي؟",
        lambda c: f"أنا {c.speaker_verb('تايه بقالي', 'تايهة بقالي')} ساعة، هو {c.pick('landmark')} فين؟",
        lambda c: f"خليك ماشي طوالي لحد ما تلاقي {c.pick('landmark')} على يمينك.",
    ],
    "shopping": [
        lambda c: f"بكام {c.pick('item')} {c.dem('item')}؟ لا يا عم غالي أوي، هتعملي أحسن سعر كام؟",
        lambda c: f"عندك من {c.pick('item')} {c.dem('item')} لون {c.pick('color')} ولا خلص؟",
        lambda c: f"ممكن أقيس {c.pick('item')} {c.dem('item')}؟",
        lambda c: f"الـ size ده صغير عليا، مفيش مقاس {c.pick('size')}؟",
        lambda c: f"في خصم على الـ item {c.dem('item')} ولا الـ price نهائي؟",
        lambda c: f"لو سمحت {c.speaker_verb('عايز', 'عايزة')} أعمل return للـ {c.pick('item')} {c.dem('item')}.",
        lambda c: f"طب مفيش offer لو خدت قطعتين؟",
        lambda c: f"طب لفهولي هدية بقى عشان {c.speaker_verb('رايح بيه', 'رايحة بيه')} مناسبة.",
    ],
    "transport": [
        lambda c: f"يا أسطى، فاضي تروح {c.pick('place')}؟",
        lambda c: f"على جنب هنا يا أسطى لو سمحت.",
        lambda c: f"المشوار لـ {c.pick('place')} بكام؟ لا ده كتير أوي.",
        lambda c: f"الزحمة دي مش طبيعية النهاردة، إحنا واقفين بقالنا ساعة.",
        lambda c: f"أنا {c.speaker_verb('طلبت', 'طلبت')} أوبر، المفروض يوصل كمان خمس دقايق.",
        lambda c: f"هو المترو شغال دلوقتي ولا قفل؟",
        lambda c: f"يا أسطى شغل العداد والنبي عشان منختلفش.",
        lambda c: f"يا ريت تمشي من طريق البحر عشان جوه زحمة.",
    ],
    "work_office": [
        lambda c: f"الـ meeting بتاع بكرة الساعة كام؟",
        lambda c: f"عملت update للـ task ولا لسه؟",
        lambda c: f"الـ deadline قرب جداً، لازم نخلص الـ {c.pick('work_item')} النهاردة.",
        lambda c: f"يا ريت تبعتلي الـ {c.pick('work_item')} على الـ email عشان أراجعه.",
        lambda c: f"ممكن تعمل cancel للـ meeting ده عشان أنا {c.speaker_verb('مشغول', 'مشغولة')} أوي.",
        lambda c: f"المدير كان بيسأل على الـ report، خلصته؟",
        lambda c: f"الـ system واقع من الصبح، مش عارف أعمل login.",
        lambda c: f"أنا {c.speaker_verb('هاخد', 'هاخد')} إجازة بكرة عشان عندي مشوار ضروري.",
    ],
    "argument": [
        lambda c: f"إنت بتقول إيه بس؟ ده مش كلامي خالص.",
        lambda c: f"لا يا سيدي، إنت كده فاهم الموضوع غلط.",
        lambda c: f"يعني إنت شايف إنك صح؟ طب براحتك.",
        lambda c: f"يا عم كبر دماغك، مش مستاهلة كل ده.",
        lambda c: f"طب ما تسمعني الأول للاخر بدل ما تقاطعني.",
        lambda c: f"خلاص قفل على الموضوع ده عشان أنا زهقت.",
        lambda c: f"ده حقي، ومحدش ليه دعوة أنا بعمل إيه.",
        lambda c: f"أنا مش هرد عليك عشان مخسرش حد.",
    ],
}

# ============================================================
# STANDALONE UTTERANCES (Persona-aware Lambdas)
# ============================================================

STANDALONE_UTTERANCES: List[Callable[[GrammarContext], str]] = [
    lambda c: f"الجو حر بطريقة مش معقولة النهاردة.",
    lambda c: f"الكهربا قطعت تاني، حاجة تزهق بجد.",
    lambda c: f"أنا {c.speaker_verb('جعان', 'جعانة')} جداً، مفيش أي أكل في البيت؟",
    lambda c: f"خلي بالك من نفسك وإنت مروح.",
    lambda c: f"والله ما كنت أعرف إنك زعلان مني.",
    lambda c: f"أنا {c.speaker_verb('هاروح', 'هاروح')} السوبرماركت أجيب حاجات وأجي، محتاج حاجة؟",
    lambda c: f"الماتش هيبدأ الساعة كام؟",
    lambda c: f"العيال ناموا ولا لسه صاحيين؟",
    lambda c: f"والله العظيم ما شفت حاجة، أنا لسه {c.speaker_verb('جاي', 'جاية')}.",
    lambda c: f"صباح الفل يا ريس، أخبارك إيه؟",
    lambda c: f"بقولك إيه، أنا هسيبلك المفتاح مع البواب.",
    lambda c: f"والنبي يا شيخ ما تعصبنيش اكتر من كده.",
    lambda c: f"يا سلام على الروقان، أخيراً خلصنا شغل.",
    lambda c: f"الراتب لسه مانزلش لحد دلوقتي، إحنا هنشحت ولا إيه؟",
    lambda c: f"طب خلينا نتكلم بكرة أحسن عشان أنا {c.speaker_verb('فاصل', 'فاصلة')} نوم.",
    lambda c: f"فين المفتاح؟ أنا {c.speaker_verb('قالب', 'قالبة')} عليه الدنيا مش لاقيه.",
]

# ============================================================
# MODIFIERS
# ============================================================

FILLERS = ["يعني", "آه", "أمم", "طب", "بص", "شوف", "يا سيدي"]

SPELLING_VARIANTS = {
    "عايز": ["عايز", "عاوز"],
    "عايزة": ["عايزة", "عاوزة"],
    "كده": ["كده", "كدا", "كدة"],
    "إزيك": ["إزيك", "إزاييك", "ازيك"],
    "دلوقتي": ["دلوقتي", "دلوقت"],
    "عشان": ["عشان", "علشان", "عَشان"],
    "إيه": ["إيه", "ايه", "أيه"],
    "ليه": ["ليه", "لييه", "لية"],
    "مش": ["مش", "مُش"],
    "هو": ["هو", "هوا", "هوه"],
}
