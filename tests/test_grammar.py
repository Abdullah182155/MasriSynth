import unittest
from src.prompt_engine.templates import GrammarContext

class TestGrammarContext(unittest.TestCase):
    def test_male_persona(self):
        ctx = GrammarContext({"gender": "Male"})
        # Masculine verb
        self.assertEqual(ctx.speaker_verb("عامل", "عاملة"), "عامل")
        self.assertEqual(ctx.speaker_verb("تايه", "تايهة"), "تايه")

    def test_female_persona(self):
        ctx = GrammarContext({"gender": "Female"})
        # Feminine verb
        self.assertEqual(ctx.speaker_verb("عامل", "عاملة"), "عاملة")
        self.assertEqual(ctx.speaker_verb("تايه", "تايهة"), "تايهة")

    def test_demonstrative_masculine(self):
        ctx = GrammarContext({"gender": "Male"})
        # Mocking a masculine item pick
        ctx.selections["item"] = {"word": "القميص", "gender": "m"}
        self.assertEqual(ctx.dem("item"), "ده")

    def test_demonstrative_feminine(self):
        ctx = GrammarContext({"gender": "Male"})
        # Mocking a feminine item pick
        ctx.selections["item"] = {"word": "الشنطة", "gender": "f"}
        self.assertEqual(ctx.dem("item"), "دي")

if __name__ == '__main__':
    unittest.main()
