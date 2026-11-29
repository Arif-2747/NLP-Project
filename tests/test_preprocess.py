"""Test suite for data preprocessing."""
import unittest
from pathlib import Path
import sys

# Ensure src is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import load_raw_dataset, build_song_profiles, DEFAULT_CSV_PATH


class TestPreprocess(unittest.TestCase):
    def test_load_raw_dataset(self):
        df = load_raw_dataset(DEFAULT_CSV_PATH)
        self.assertEqual(len(df), 4864)
        required_cols = {
            "User_ID",
            "Song_Name",
            "Artist_Name",
            "Word",
            "Meaning",
            "Polarity_Score",
            "Word_Sentiment",
        }
        self.assertTrue(required_cols.issubset(set(df.columns)))
        self.assertEqual(df["Song_Name"].nunique(), 125)
        self.assertEqual(df["Artist_Name"].nunique(), 102)

    def test_build_song_profiles(self):
        profiles_df = build_song_profiles(DEFAULT_CSV_PATH)
        self.assertEqual(len(profiles_df), 125)

        # Total canonical word-meaning annotations across all 125 songs
        total_words = profiles_df["words"].apply(len).sum()
        self.assertEqual(total_words, 691)

        # Validate every song profile entry
        for _, row in profiles_df.iterrows():
            self.assertGreaterEqual(row["mean_polarity"], -1.0)
            self.assertLessEqual(row["mean_polarity"], 1.0)
            self.assertTrue(len(str(row["artist_name"])) > 0)
            self.assertTrue(len(row["semantic_text"]) > 40)
            self.assertTrue(len(row["words"]) >= 3)
            self.assertTrue(len(row["uplifting_role"]) > 10)


if __name__ == "__main__":
    unittest.main()
