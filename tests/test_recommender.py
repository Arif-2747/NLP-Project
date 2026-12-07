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
        # Force deterministic offline fallback in unit tests so CI never blocks on network calls
        cls.recommender = SentimentSongRecommender(api_key="")

    def test_sentiment_analysis(self):
        neg_res = self.recommender.analyze_sentiment("I am heartbroken, crying, and feeling terrible.")
        self.assertEqual(neg_res["label"], "Negative")
        self.assertLess(neg_res["compound"], -0.4)

        pos_res = self.recommender.analyze_sentiment("I am so thrilled, happy, and dancing with excitement!")
        self.assertEqual(pos_res["label"], "Positive")
        self.assertGreater(pos_res["compound"], 0.4)

    def test_semantic_similarity(self):
        sims = self.recommender.compute_semantic_similarity("I have so much heartbreak and regret over goodbye")
        self.assertEqual(len(sims), 125)
        self.assertTrue(any(s > 0.0 for s in sims))

    def test_mood_matching_sad_input(self):
        result = self.recommender.recommend("I am heartbroken and full of regret after saying goodbye to someone I love.")
        match_song = result["mood_match"]
        self.assertLess(match_song["mean_polarity"], 0.0)
        self.assertTrue(len(match_song["artist_name"]) > 0)
        self.assertTrue(len(match_song["explanation"]) > 30)

    def test_mood_uplifting_sad_input(self):
        result = self.recommender.recommend("I feel so exhausted and sad today, everything is falling apart.")
        uplift_song = result["mood_uplift"]
        self.assertGreater(uplift_song["mean_polarity"], 0.2)
        self.assertNotEqual(uplift_song["song_name"], result["mood_match"]["song_name"])
        self.assertTrue(len(uplift_song["explanation"]) > 30)

    def test_high_energy_input(self):
        result = self.recommender.recommend("Let's go party and dance all night with great energy!")
        match_song = result["mood_match"]
        uplift_song = result["mood_uplift"]
        self.assertGreater(match_song["mean_polarity"], 0.2)
        self.assertGreater(uplift_song["mean_polarity"], 0.2)
        self.assertNotEqual(match_song["song_name"], uplift_song["song_name"])

    def test_gemini_fallback(self):
        explainer = GeminiExplainer(api_key="your_gemini_api_key_here", model_name="gemini-3.8-flash")
        self.assertFalse(explainer.is_available())
        self.assertEqual(explainer.model_name, "gemini-3.8-flash")
        exp, err = explainer.explain(
            user_input="Feeling tired",
            user_sentiment={"compound": -0.5, "label": "Negative"},
            song_rec={
                "song_name": "Fix You",
                "artist_name": "Coldplay",
                "emotion_category": "Bittersweet / Emotional Arc",
                "mean_polarity": 0.0,
                "words": ["tears", "lose", "tired", "fix", "home", "lights"],
                "uplifting_role": "Healing bridge - moves through struggle toward comfort and hope.",
                "matched_keywords": ["tired"]
            },
            goal_type="Mood Uplifting"
        )
        self.assertIsNotNone(err)
        self.assertIn("Fix You", exp)
        self.assertIn("Coldplay", exp)
        self.assertIn("-0.50", exp)

    def test_find_matched_keywords(self):
        matched = self.recommender.find_matched_keywords(
            "I made goals about darkness and regrets today",
            ["mad", "go", "dark", "regret", "happy"],
        )
        # Short words ('mad', 'go') must not false-match 'made'/'goals'
        self.assertEqual(matched, ["dark", "regret"])
        # Stem match, not prefix: "good" must not match "go", "sadness" must match "sad"
        self.assertEqual(self.recommender.find_matched_keywords("good sadness", ["go", "sad"]), ["sad"])

    def test_offline_result_reports_no_llm(self):
        result = self.recommender.recommend("I feel tired")
        self.assertFalse(result["llm_used"])
        self.assertIsNone(result["llm_error"])

    def test_gemini_error_falls_back_honestly(self):
        from unittest.mock import MagicMock

        rec = SentimentSongRecommender(api_key="")
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = RuntimeError("quota exceeded")
        rec.explainer.client = fake_client

        result = rec.recommend("Feeling lonely tonight.")
        self.assertFalse(result["llm_used"])
        self.assertIn("quota exceeded", result["llm_error"] or "")
        self.assertEqual(fake_client.models.generate_content.call_count, 1)
        self.assertTrue(len(result["mood_match"]["explanation"]) > 30)

    def test_gemini_pair_failover_on_503_and_504(self):
        from unittest.mock import MagicMock, patch

        rec = SentimentSongRecommender(api_key="", model_name="gemini-3.8-flash")
        fake_resp = MagicMock()
        fake_resp.text = '{"mood_match": "Warm match text.", "mood_uplift": "Bright uplift text."}'
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = [
            RuntimeError("503 UNAVAILABLE: high demand"),
            fake_resp,
        ]
        rec.explainer.client = fake_client

        with patch("src.recommender.time.sleep"):
            result = rec.recommend("Feeling lonely tonight.")

        self.assertTrue(result["llm_used"])
        self.assertIsNone(result["llm_error"])
        self.assertEqual(result["llm_model"], "gemini-3.5-flash-lite")
        self.assertEqual(fake_client.models.generate_content.call_count, 2)
        self.assertEqual(result["mood_match"]["explanation"], "Warm match text.")
        self.assertEqual(result["mood_uplift"]["explanation"], "Bright uplift text.")

    def test_empty_input_raises_error(self):
        with self.assertRaises(ValueError):
            self.recommender.recommend("   ")


if __name__ == "__main__":
    unittest.main()
