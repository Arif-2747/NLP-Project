"""Test suite for core NLP recommender engine and Gemini explainer fallback."""
import unittest
from pathlib import Path
import sys

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.recommender import SentimentSongRecommender, GeminiExplainer


class TestRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recommender = SentimentSongRecommender()

    def test_sentiment_analysis(self):
        # Negative test case
        neg_res = self.recommender.analyze_sentiment("I am heartbroken, crying, and feeling terrible.")
        self.assertEqual(neg_res["label"], "Negative")
        self.assertLess(neg_res["compound"], -0.4)
        
        # Positive test case
        pos_res = self.recommender.analyze_sentiment("I am so thrilled, happy, and dancing with excitement!")
        self.assertEqual(pos_res["label"], "Positive")
        self.assertGreater(pos_res["compound"], 0.4)

    def test_semantic_similarity(self):
        # Text sharing keywords with 'Someone Like You'
        sims = self.recommender.compute_semantic_similarity("I have so much heartbreak and regret over goodbye")
        self.assertEqual(len(sims), 8)
        self.assertTrue(any(s > 0.0 for s in sims))

    def test_mood_matching_sad_input(self):
        # Sad input should recommend Someone Like You or Fix You for matching
        result = self.recommender.recommend("I feel so heartbroken, sad and exhausted today.")
        match_song = result["mood_match"]["song_name"]
        self.assertIn(match_song, ["Someone Like You", "Fix You"])
        self.assertTrue(len(result["mood_match"]["explanation"]) > 30)

    def test_mood_uplifting_sad_input(self):
        # For sad input, uplifting should offer comfort/healing or relaxation
        result = self.recommender.recommend("I feel so heartbroken, sad and exhausted today.")
        uplift_song = result["mood_uplift"]["song_name"]
        self.assertIn(uplift_song, ["Fix You", "Weightless", "Clair de Lune", "Stronger", "Happy"])
        self.assertTrue(len(result["mood_uplift"]["explanation"]) > 30)

    def test_high_energy_input(self):
        # Energetic party input
        result = self.recommender.recommend("Let's go party and dance all night with great energy!")
        match_song = result["mood_match"]["song_name"]
        self.assertIn(match_song, ["Uptown Funk", "Happy"])

    def test_gemini_fallback(self):
        # Test explainer works with dummy/no key via fallback and honors model_name
        explainer = GeminiExplainer(api_key="your_gemini_api_key_here", model_name="gemini-2.5-pro")
        self.assertFalse(explainer.is_available())
        self.assertEqual(explainer.model_name, "gemini-2.5-pro")
        exp = explainer.explain(
            user_input="Feeling tired",
            user_sentiment={"compound": -0.5, "label": "Negative"},
            song_rec={
                "song_name": "Weightless",
                "emotion_category": "Deep Relaxation",
                "mean_polarity": 0.53,
                "words": ["weightless", "relax", "breathe"],
                "uplifting_role": "Anti-anxiety and stress relief",
                "matched_keywords": []
            },
            goal_type="Mood Uplifting"
        )
        self.assertIn("Weightless", exp)
        self.assertIn("-0.50", exp)

    def test_empty_input_raises_error(self):
        with self.assertRaises(ValueError):
            self.recommender.recommend("   ")


if __name__ == "__main__":
    unittest.main()
