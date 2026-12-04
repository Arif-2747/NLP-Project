"""
Data preprocessing module for Song Sentiment & Emotion Recommendation.
Processes 'lyric_words_meaning.csv' into structured song semantic and sentiment profiles.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple
import pandas as pd


DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "lyric_words_meaning.csv"


def _classify_emotion_profile(
    mean_polarity: float,
    min_polarity: float,
    max_polarity: float,
    pos_ratio: float,
) -> Tuple[str, str]:
    """Derive emotion category and uplifting role directly from song polarity distribution."""
    if mean_polarity <= -0.35:
        return (
            "Deep Sorrow / Heavy Melancholy",
            "Cathartic release - gives voice to intense pain and heavy emotion.",
        )
    if mean_polarity <= -0.10:
        return (
            "Melancholy / Reflective Sadness",
            "Emotional validation - gently acknowledges sorrow, loss, or longing.",
        )
    if mean_polarity <= 0.15:
        if max_polarity >= 0.4 and min_polarity <= -0.4:
            return (
                "Bittersweet / Emotional Arc",
                "Healing bridge - moves through struggle toward comfort and hope.",
            )
        return (
            "Balanced / Contemplative",
            "Grounding perspective - offers thoughtful, steady reflection.",
        )
    if mean_polarity <= 0.40:
        return (
            "Hopeful / Resilient Drive",
            "Empowerment & momentum - channels grit, strength, and steady optimism.",
        )
    if pos_ratio >= 0.8:
        return (
            "Uplifting / Joyful Energy",
            "Mood elevation - brightens outlook with warmth, joy, or celebration.",
        )
    return (
        "Warm / Optimistic Groove",
        "Positive lift - encourages confidence, lightness, and forward motion.",
    )


def load_raw_dataset(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset and validate column structure."""
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = {
        "User_ID",
        "Song_Name",
        "Artist_Name",
        "Word",
        "Meaning",
        "Polarity_Score",
        "Word_Sentiment",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    df = df.dropna(subset=list(required_cols)).copy()
    df["Polarity_Score"] = pd.to_numeric(df["Polarity_Score"], errors="raise")
    if df.empty:
        raise ValueError("Dataset contains no valid rows after validation.")
    return df


def build_song_profiles(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Extract unique semantic and sentiment profiles for each song."""
    df = load_raw_dataset(csv_path)

    unique_entries = df[
        ["Song_Name", "Artist_Name", "Word", "Meaning", "Polarity_Score", "Word_Sentiment"]
    ].drop_duplicates()

    profiles: List[Dict[str, Any]] = []
    for (song_key, artist_key), group in unique_entries.groupby(["Song_Name", "Artist_Name"], sort=False):
        song_name, artist_name = str(song_key), str(artist_key)
        words = group["Word"].astype(str).tolist()
        meanings = group["Meaning"].astype(str).tolist()
        polarities = group["Polarity_Score"].astype(float).tolist()
        sentiments = group["Word_Sentiment"].astype(str).tolist()

        num_words = len(words)
        mean_polarity = round(sum(polarities) / num_words, 4)
        min_polarity = round(min(polarities), 4)
        max_polarity = round(max(polarities), 4)
        pos_ratio = round(sum(1 for s in sentiments if s == "Positive") / num_words, 4)

        emotion_category, uplifting_role = _classify_emotion_profile(
            mean_polarity, min_polarity, max_polarity, pos_ratio
        )
        word_meaning_pairs = ", ".join(f"{w}: {m}" for w, m in zip(words, meanings))

        profiles.append({
            "song_name": song_name,
            "artist_name": artist_name,
            "mean_polarity": mean_polarity,
            "min_polarity": min_polarity,
            "max_polarity": max_polarity,
            "pos_ratio": pos_ratio,
            "words": words,
            "meanings": meanings,
            "emotion_category": emotion_category,
            "uplifting_role": uplifting_role,
            "semantic_text": (
                f"Song: {song_name} by {artist_name}. "
                f"Emotion: {emotion_category}. "
                f"Key lyric words and meanings: {word_meaning_pairs}."
            ),
            "num_words": num_words,
        })

    return pd.DataFrame(profiles).sort_values("mean_polarity").reset_index(drop=True)


if __name__ == "__main__":
    profiles = build_song_profiles()
    print(f"Successfully processed {len(profiles)} song profiles across {profiles['artist_name'].nunique()} artists:\n")
    for _, row in profiles.head(10).iterrows():
        print(f"• {row['song_name']:<30} | {row['artist_name']:<22} | {row['mean_polarity']:+.2f} | {row['emotion_category']}")
