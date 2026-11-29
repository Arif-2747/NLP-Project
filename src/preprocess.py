"""
Data preprocessing module for Song Sentiment & Emotion Recommendation.
Processes 'lyric_words_meaning.csv' into structured song semantic and sentiment profiles.
"""

from pathlib import Path
from typing import Dict, Any, List, Tuple
import pandas as pd


# Default dataset path relative to project root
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
    return df


def build_song_profiles(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """
    Extract unique semantic and sentiment profiles for each song.

    Returns:
        pd.DataFrame with one row per song, containing artist name, aggregated polarity
        scores, unique words, meanings, rich semantic corpus, and derived emotion metadata.
    """
    df = load_raw_dataset(csv_path)

    # Extract unique canonical annotations per song
    unique_entries = df[
        ["Song_Name", "Artist_Name", "Word", "Meaning", "Polarity_Score", "Word_Sentiment"]
    ].drop_duplicates()

    profiles: List[Dict[str, Any]] = []

    for song_key, group in unique_entries.groupby(["Song_Name", "Artist_Name"]):
        song_name, artist_name = str(song_key[0]), str(song_key[1])
        words = group["Word"].astype(str).tolist()
        meanings = group["Meaning"].astype(str).tolist()
        polarities = [float(p) for p in group["Polarity_Score"].tolist()]
        sentiments = group["Word_Sentiment"].astype(str).tolist()

        word_meaning_pairs = [f"{w}: {m}" for w, m in zip(words, meanings)]

        mean_polarity = round(sum(polarities) / len(polarities), 4)
        min_polarity = round(min(polarities), 4)
        max_polarity = round(max(polarities), 4)

        num_words = len(words)
        pos_ratio = round(sum(1 for s in sentiments if s == "Positive") / num_words, 4)
        neg_ratio = round(sum(1 for s in sentiments if s == "Negative") / num_words, 4)

        sentiment_counts = pd.Series(sentiments).value_counts()
        dominant_sentiment = str(sentiment_counts.index[0])

        emotion_category, uplifting_role = _classify_emotion_profile(
            mean_polarity, min_polarity, max_polarity, pos_ratio
        )

        semantic_text = (
            f"Song: {song_name} by {artist_name}. "
            f"Emotion: {emotion_category}. "
            f"Key lyric words and meanings: {', '.join(word_meaning_pairs)}."
        )

        profiles.append({
            "song_name": song_name,
            "artist_name": artist_name,
            "mean_polarity": mean_polarity,
            "min_polarity": min_polarity,
            "max_polarity": max_polarity,
            "pos_ratio": pos_ratio,
            "neg_ratio": neg_ratio,
            "dominant_sentiment": dominant_sentiment,
            "words": words,
            "meanings": meanings,
            "word_meaning_pairs": word_meaning_pairs,
            "emotion_category": emotion_category,
            "description": f"{emotion_category} — themes: {', '.join(words[:4])}.",
            "uplifting_role": uplifting_role,
            "semantic_text": semantic_text,
            "num_words": num_words,
        })

    profile_df = pd.DataFrame(profiles).sort_values("mean_polarity").reset_index(drop=True)
    return profile_df


if __name__ == "__main__":
    profiles = build_song_profiles()
    print(f"Successfully processed {len(profiles)} song profiles across {profiles['artist_name'].nunique()} artists:\n")
    for _, row in profiles.head(10).iterrows():
        print(f"• {row['song_name']:<30} | {row['artist_name']:<22} | {row['mean_polarity']:+.2f} | {row['emotion_category']}")
