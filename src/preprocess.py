"""
Data preprocessing module for Song Sentiment & Emotion Recommendation.
Processes 'lyric_words_meaning (1).csv' into structured song semantic and sentiment profiles.
"""

from pathlib import Path
from typing import Dict, Any, List
import pandas as pd


# Default dataset path relative to project root
DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "lyric_words_meaning (1).csv"

# Pre-defined emotional archetype tags for interpretability
SONG_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "Someone Like You": {
        "emotion_category": "Sadness / Heartbreak",
        "description": "Deep melancholy, longing, and emotional processing of loss.",
        "uplifting_role": "Cathartic release - helps acknowledge and release sadness.",
        "tags": ["heartbreak", "sadness", "regret", "memories", "grief", "melancholy"]
    },
    "Fix You": {
        "emotion_category": "Grief / Healing & Comfort",
        "description": "Moving through emotional exhaustion and sorrow towards hope and comfort.",
        "uplifting_role": "Comforting & restorative - provides light, hope, and emotional support.",
        "tags": ["tears", "exhaustion", "grief", "comfort", "healing", "hope", "tired"]
    },
    "Clair de Lune": {
        "emotion_category": "Calm / Tranquil / Peaceful",
        "description": "Gentle, reflective classical piece evoking stillness, moonlight, and peaceful dreams.",
        "uplifting_role": "Soothing & grounding - calms an overactive or distressed mind.",
        "tags": ["calm", "peaceful", "moonlight", "dream", "quiet", "sleep", "serene"]
    },
    "Weightless": {
        "emotion_category": "Deep Relaxation / Stress Relief",
        "description": "Ambient therapeutic soundscape designed to reduce anxiety and slow heart rate.",
        "uplifting_role": "Anti-anxiety & relaxation - dissolves stress and restores emotional equilibrium.",
        "tags": ["relax", "stress-relief", "breathe", "ambient", "meditation", "weightless"]
    },
    "Stronger": {
        "emotion_category": "Resilience / Overcoming Adversity",
        "description": "High-drive empowerment anthem focused on turning pain into strength and tenacity.",
        "uplifting_role": "Empowerment & grit - reframes hardship as fuel for self-improvement.",
        "tags": ["resilience", "empowerment", "stronger", "grit", "motivation", "determination"]
    },
    "Eye of the Tiger": {
        "emotion_category": "Drive / Motivation / Triumph",
        "description": "High-octane anthem celebrating fighting spirit, perseverance, and winning glory.",
        "uplifting_role": "Energizing & motivating - fires up adrenaline and competitive drive.",
        "tags": ["motivation", "fight", "workout", "glory", "perseverance", "triumph", "focus"]
    },
    "Happy": {
        "emotion_category": "Pure Joy / Cheerful / Playful",
        "description": "Infectious, joyful celebration of happiness, lightheartedness, and positivity.",
        "uplifting_role": "Instant cheer - elevates mood with pure joy and contagious optimism.",
        "tags": ["joy", "happy", "sunshine", "cheerful", "playful", "celebration", "fun"]
    },
    "Uptown Funk": {
        "emotion_category": "Euphoric / Energetic / Party",
        "description": "Funky, confident dance groove brimming with swagger, charisma, and rhythm.",
        "uplifting_role": "Hype & confidence - boosts energy, swagger, and celebration.",
        "tags": ["dance", "party", "energy", "swagger", "groove", "confident", "excited"]
    }
}


def load_raw_dataset(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset and validate column structure."""
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    
    df = pd.read_csv(csv_path)
    required_cols = {"User_ID", "Song_Name", "Word", "Meaning", "Polarity_Score", "Word_Sentiment"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df


def build_song_profiles(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """
    Extract unique semantic and sentiment profiles for each song.
    
    Returns:
        pd.DataFrame with one row per song, containing aggregated polarity scores,
        unique words, meanings, rich semantic corpus, and archetype metadata.
    """
    df = load_raw_dataset(csv_path)
    
    # Extract unique canonical annotations per song
    unique_entries = df[["Song_Name", "Word", "Meaning", "Polarity_Score", "Word_Sentiment"]].drop_duplicates()
    
    profiles: List[Dict[str, Any]] = []
    
    for song_key, group in unique_entries.groupby("Song_Name"):
        song_name = str(song_key)
        words = group["Word"].tolist()
        meanings = group["Meaning"].tolist()
        polarities = group["Polarity_Score"].tolist()
        sentiments = group["Word_Sentiment"].tolist()
        
        # Word-meaning pair text for semantic matching
        word_meaning_pairs = [f"{w}: {m}" for w, m in zip(words, meanings)]
        
        # Metadata archetype
        archetype = SONG_ARCHETYPES.get(
            song_name,
            {
                "emotion_category": "General",
                "description": "",
                "uplifting_role": "",
                "tags": []
            }
        )
        
        # Build comprehensive semantic text for TF-IDF / NLP embedding
        semantic_text = (
            f"Song: {song_name}. "
            f"Emotion: {archetype['emotion_category']}. "
            f"Description: {archetype['description']} "
            f"Key lyric words and meanings: {', '.join(word_meaning_pairs)}. "
            f"Tags: {', '.join(archetype['tags'])}."
        )
        
        # Calculate summary statistics
        mean_polarity = round(float(sum(polarities) / len(polarities)), 4)
        min_polarity = round(float(min(polarities)), 4)
        max_polarity = round(float(max(polarities)), 4)
        
        # Dominant sentiment calculation
        sentiment_counts = pd.Series(sentiments).value_counts()
        dominant_sentiment = sentiment_counts.index[0]
        
        profiles.append({
            "song_name": song_name,
            "mean_polarity": mean_polarity,
            "min_polarity": min_polarity,
            "max_polarity": max_polarity,
            "dominant_sentiment": dominant_sentiment,
            "words": words,
            "meanings": meanings,
            "word_meaning_pairs": word_meaning_pairs,
            "emotion_category": archetype["emotion_category"],
            "description": archetype["description"],
            "uplifting_role": archetype["uplifting_role"],
            "tags": archetype["tags"],
            "semantic_text": semantic_text,
            "num_words": len(words)
        })
    
    profile_df = pd.DataFrame(profiles).sort_values("mean_polarity").reset_index(drop=True)
    return profile_df


if __name__ == "__main__":
    profiles = build_song_profiles()
    print(f"Successfully processed {len(profiles)} song profiles:\n")
    for _, row in profiles.iterrows():
        print(f"• {row['song_name']:<20} | Mean Polarity: {row['mean_polarity']:+.2f} | Category: {row['emotion_category']}")

