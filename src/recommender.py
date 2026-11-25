"""
Core NLP Recommendation Engine & Gemini LLM Explanation Layer.
Combines VADER sentiment analysis, TF-IDF cosine similarity, and Google Gemini
to recommend songs matching or uplifting the user's emotional state.
"""

import os
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
from dotenv import load_dotenv
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import build_song_profiles, DEFAULT_CSV_PATH

# Ensure project local nltk_data is searched first
PROJECT_ROOT = Path(__file__).resolve().parent.parent
nltk_local_data = str(PROJECT_ROOT / "nltk_data")
if nltk_local_data not in nltk.data.path:
    nltk.data.path.insert(0, nltk_local_data)

# Load environment variables from .env file
load_dotenv()


class GeminiExplainer:
    """Handles LLM-powered emotional reasoning using Google Gemini API."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = (model_name or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash").strip()
        self.client = None
        if self.api_key and self.api_key.strip() and self.api_key != "your_gemini_api_key_here":
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key.strip())
            except Exception:
                self.client = None

    def is_available(self) -> bool:
        """Check if Gemini client is configured and available."""
        return self.client is not None

    def explain(
        self,
        user_input: str,
        user_sentiment: Dict[str, Any],
        song_rec: Dict[str, Any],
        goal_type: str  # "Mood Matching" or "Mood Uplifting"
    ) -> str:
        """
        Generate natural language reasoning for the recommendation.
        If Gemini is available, uses LLM generation; otherwise falls back to deterministic NLP explanation.
        """
        if self.client is not None:
            try:
                prompt = (
                    f"You are an empathetic, insightful Music & NLP specialist explaining a song recommendation.\n\n"
                    f"User's Statement: \"{user_input}\"\n"
                    f"Detected Sentiment: Polarity Score {user_sentiment['compound']:.2f} "
                    f"({user_sentiment['label']})\n"
                    f"Recommendation Mode: {goal_type}\n"
                    f"Recommended Song: {song_rec['song_name']}\n"
                    f"Song Emotional Category: {song_rec['emotion_category']}\n"
                    f"Song Lyrical Keywords: {', '.join(song_rec['words'])}\n"
                    f"Song Uplifting Role: {song_rec['uplifting_role']}\n"
                    f"Matched Themes: {', '.join(song_rec.get('matched_keywords', [])) or 'General emotional alignment'}\n\n"
                    f"Instructions: Write a warm, thoughtful explanation (2-3 short paragraphs) addressing the user. "
                    f"Explain why this specific song was chosen for their emotional state, how the lyrics/themes relate "
                    f"to what they said, and how listening to it will fulfill the {goal_type.lower()} goal. "
                    f"Keep it conversational, natural, and validating."
                )

                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt
                )
                if response and response.text:
                    return response.text.strip()
            except Exception:
                # Graceful fallback on API error / quota / sandbox block
                pass

        return self._rule_based_fallback(user_input, user_sentiment, song_rec, goal_type)

    def _rule_based_fallback(
        self,
        user_input: str,
        user_sentiment: Dict[str, Any],
        song_rec: Dict[str, Any],
        goal_type: str
    ) -> str:
        """Deterministic explanation fallback when LLM API is offline or unconfigured."""
        comp = user_sentiment["compound"]
        matched = song_rec.get("matched_keywords", [])
        matched_str = f"notably relating to '{', '.join(matched)}'" if matched else "across its emotional themes"
        
        if goal_type == "Mood Matching":
            return (
                f"Your input reflects a {user_sentiment['label'].lower()} sentiment with a polarity valence of {comp:+.2f}. "
                f"We recommend '{song_rec['song_name']}' because it directly mirrors your current state ({song_rec['emotion_category']}). "
                f"The song's core lyric keywords ({', '.join(song_rec['words'])}) share strong semantic alignment with your words, {matched_str}. "
                f"Listening to this track provides emotional validation and a safe space to process how you are feeling."
            )
        else:
            return (
                f"Starting from your current {user_sentiment['label'].lower()} sentiment ({comp:+.2f}), "
                f"we recommend '{song_rec['song_name']}' to serve an uplifting role. "
                f"This track focuses on {song_rec['emotion_category']} with a target polarity of {song_rec['mean_polarity']:+.2f}. "
                f"Its purpose is {song_rec['uplifting_role'].lower()}. "
                f"By immersing yourself in lyric themes like {', '.join(song_rec['words'])}, this song helps shift your emotional momentum towards healing, comfort, and positive energy."
            )


class SentimentSongRecommender:
    """
    Main NLP Pipeline combining VADER sentiment analysis, TF-IDF cosine similarity,
    and Gemini LLM explanation generation.
    """

    def __init__(
        self,
        csv_path: Path = DEFAULT_CSV_PATH,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.csv_path = csv_path
        self.profiles_df = build_song_profiles(csv_path)
        
        # 1. Initialize NLTK VADER
        self.vader = SentimentIntensityAnalyzer()
        
        # 2. Initialize and fit TF-IDF on song semantic text
        self.tfidf = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b"
        )
        self.song_tfidf_matrix = self.tfidf.fit_transform(self.profiles_df["semantic_text"].tolist())
        
        # 3. Initialize Gemini Explainer
        self.explainer = GeminiExplainer(api_key=api_key, model_name=model_name)

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of user text using NLTK VADER.
        
        Returns:
            Dict containing compound, pos, neg, neu scores and categorical label.
        """
        scores = self.vader.polarity_scores(text)
        compound = scores["compound"]
        
        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"
            
        return {
            "compound": compound,
            "pos": scores["pos"],
            "neg": scores["neg"],
            "neu": scores["neu"],
            "label": label
        }

    def compute_semantic_similarity(self, text: str) -> np.ndarray:
        """Compute cosine similarity between user input and all song semantic profiles."""
        user_vector = self.tfidf.transform([text])
        similarities = cosine_similarity(user_vector, self.song_tfidf_matrix).flatten()
        return similarities

    def find_matched_keywords(self, text: str, song_words: List[str]) -> List[str]:
        """Extract lyric keywords explicitly mentioned or rooted in user text."""
        text_lower = text.lower()
        matched = []
        for word in song_words:
            # Check direct occurrence or word boundary match
            if re.search(rf"\b{re.escape(word.lower())}", text_lower):
                matched.append(word)
        return matched

    def recommend(self, user_input: str) -> Dict[str, Any]:
        """
        End-to-end recommendation returning both Mood Matching and Mood Uplifting recommendations,
        complete with NLP metrics and contextual reasoning.
        """
        if not user_input or not user_input.strip():
            raise ValueError("User input text cannot be empty.")
            
        user_sent = self.analyze_sentiment(user_input)
        similarities = self.compute_semantic_similarity(user_input)
        user_polarity = user_sent["compound"]
        
        candidates = []
        for idx, row in enumerate(self.profiles_df.to_dict("records")):
            song_polarity = float(row["mean_polarity"])
            sem_sim = float(similarities[idx])
            matched_kw = self.find_matched_keywords(user_input, row["words"])
            
            # 1. Mood Matching Score:
            # High when song polarity is close to user polarity AND semantic similarity is high
            polarity_dist = abs(user_polarity - song_polarity)
            polarity_alignment = max(0.0, 1.0 - (polarity_dist / 2.0))
            match_score = (0.5 * polarity_alignment) + (0.5 * sem_sim)
            # Small bonus if exact lyric keywords matched
            if matched_kw:
                match_score += 0.1 * min(len(matched_kw), 3)

            # 2. Mood Uplifting Score:
            # Purpose: Provide psychological relief, comfort, or elevation
            if user_polarity < -0.05:
                # User is negative/distressed:
                # Soothing (Weightless/Clair de Lune), Comfort (Fix You), or Resilience (Stronger)
                if row["song_name"] in ["Fix You", "Weightless", "Clair de Lune", "Stronger"]:
                    uplift_bonus = 0.5
                elif row["song_name"] in ["Happy", "Eye of the Tiger"]:
                    uplift_bonus = 0.3
                else:
                    uplift_bonus = 0.0
                uplift_score = uplift_bonus + (0.3 * max(0.0, song_polarity)) + (0.2 * sem_sim)
            elif user_polarity <= 0.2:
                # User is neutral or mildly calm:
                # Energize or inspire (Happy, Eye of the Tiger, Stronger, Uptown Funk)
                if row["song_name"] in ["Happy", "Eye of the Tiger", "Uptown Funk", "Stronger"]:
                    uplift_bonus = 0.5
                else:
                    uplift_bonus = 0.2
                uplift_score = uplift_bonus + (0.3 * max(0.0, song_polarity)) + (0.2 * sem_sim)
            else:
                # User is already positive:
                # Amplify energy & joy (Happy, Uptown Funk, Eye of the Tiger)
                if row["song_name"] in ["Uptown Funk", "Happy", "Eye of the Tiger"]:
                    uplift_bonus = 0.6
                else:
                    uplift_bonus = 0.1
                uplift_score = uplift_bonus + (0.3 * song_polarity) + (0.1 * sem_sim)
                
            candidates.append({
                "song_name": row["song_name"],
                "mean_polarity": row["mean_polarity"],
                "emotion_category": row["emotion_category"],
                "description": row["description"],
                "uplifting_role": row["uplifting_role"],
                "words": row["words"],
                "matched_keywords": matched_kw,
                "semantic_similarity": round(sem_sim, 4),
                "match_score": round(match_score, 4),
                "uplift_score": round(uplift_score, 4)
            })

        # Sort for Mood Matching (highest match_score)
        match_ranked = sorted(candidates, key=lambda x: x["match_score"], reverse=True)
        top_match = match_ranked[0]

        # Sort for Mood Uplifting (highest uplift_score, prefer different song if feasible)
        uplift_ranked = sorted(candidates, key=lambda x: x["uplift_score"], reverse=True)
        # Avoid picking the exact same song for uplift if user is sad and top match was sad
        top_uplift = uplift_ranked[0]
        if top_uplift["song_name"] == top_match["song_name"] and user_polarity < -0.05:
            # Choose the next best uplifting song that has a positive shift
            for cand in uplift_ranked[1:]:
                if cand["mean_polarity"] > 0.1:
                    top_uplift = cand
                    break

        # Generate Explanations
        match_explanation = self.explainer.explain(
            user_input=user_input,
            user_sentiment=user_sent,
            song_rec=top_match,
            goal_type="Mood Matching"
        )
        
        uplift_explanation = self.explainer.explain(
            user_input=user_input,
            user_sentiment=user_sent,
            song_rec=top_uplift,
            goal_type="Mood Uplifting"
        )

        return {
            "user_input": user_input,
            "sentiment": user_sent,
            "mood_match": {
                **top_match,
                "explanation": match_explanation
            },
            "mood_uplift": {
                **top_uplift,
                "explanation": uplift_explanation
            },
            "all_ranked_matching": match_ranked[:3],
            "all_ranked_uplifting": uplift_ranked[:3],
            "llm_used": self.explainer.is_available(),
            "llm_model": self.explainer.model_name,
        }


if __name__ == "__main__":
    recommender = SentimentSongRecommender()
    sample_text = "I feel so exhausted and sad today, everything is falling apart."
    result = recommender.recommend(sample_text)
    
    print("\n--- NLP ANALYSIS ---")
    print(f"Input: {result['user_input']}")
    print(f"Sentiment: {result['sentiment']}")
    
    print("\n--- 1. MOOD MATCHING RECOMMENDATION ---")
    print(f"Song: {result['mood_match']['song_name']} (Category: {result['mood_match']['emotion_category']})")
    print(f"Explanation:\n{result['mood_match']['explanation']}")
    
    print("\n--- 2. MOOD UPLIFTING RECOMMENDATION ---")
    print(f"Song: {result['mood_uplift']['song_name']} (Role: {result['mood_uplift']['uplifting_role']})")
    print(f"Explanation:\n{result['mood_uplift']['explanation']}")
