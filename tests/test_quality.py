import unittest
from src.quality.scorer import QualityScorer

class TestQualityScorer(unittest.TestCase):
    def setUp(self):
        # We don't need a real db or config just to test the math
        self.scorer = QualityScorer({"quality": {}})

    def test_duration_scoring(self):
        # Optimal duration
        self.assertGreater(self.scorer._score_duration(5.0), 0.9)
        
        # Too short
        self.assertLess(self.scorer._score_duration(0.5), 0.5)
        
        # Too long
        self.assertLess(self.scorer._score_duration(20.0), 0.7)

    def test_repetition_penalty(self):
        # No repetition
        self.assertEqual(self.scorer._score_repetition("ألو مين معايا؟ أنا أحمد"), 1.0)
        
        # High repetition (should penalize)
        self.assertLess(self.scorer._score_repetition("يا يا يا يا عم عم عم"), 0.8)

    def test_language_scoring(self):
        # All Arabic
        self.assertEqual(self.scorer._score_language("مرحبا بك في مصر"), 1.0)
        
        # Mixed (mostly English)
        score = self.scorer._score_language("Please ابعتلي الـ email tomorrow morning")
        self.assertGreater(score, 0.1)
        self.assertLess(score, 1.0)
        
        # All English (should fail for an Arabic dataset)
        self.assertLess(self.scorer._score_language("Hello how are you today"), 0.3)

if __name__ == '__main__':
    unittest.main()
