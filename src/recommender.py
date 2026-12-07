"""
Core NLP Recommendation Engine & Gemini LLM Explanation Layer.
Combines VADER sentiment analysis, TF-IDF cosine similarity, and Google Gemini
to recommend songs matching or uplifting the user's emotional state.
"""

from functools import lru_cache
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import build_song_profiles, DEFAULT_CSV_PATH

# Ensure project local nltk_data is searched first
PROJECT_ROOT = Path(__file__).resolve().parent.parent
nltk_local_data = str(PROJECT_ROOT / "nltk_data")
if nltk_local_data not in nltk.data.path:
    nltk.data.path.insert(0, nltk_local_data)

load_dotenv()

# Stems are reused across every query, so cache them
_stem = lru_cache(maxsize=None)(PorterStemmer().stem)


class GeminiExplainer:
    """Handles LLM-powered emotional reasoning using Google Gemini API."""

    FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.1-flash-lite")

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        # Honor explicit empty string so callers/tests can force offline fallback
        self.api_key = os.getenv("GEMINI_API_KEY") if api_key is None else api_key
        self.model_name = (model_name or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash").strip()
        self.last_model_used = self.model_name
        self.client = None
        if self.api_key and self.api_key.strip() and self.api_key != "your_gemini_api_key_here":
            try:
                from google import genai
                from google.genai import types
                # 60 s cap to tolerate Gemini cold starts without freezing the UI indefinitely
                self.client = genai.Client(
                    api_key=self.api_key.strip(),
                    http_options=types.HttpOptions(timeout=60_000),
                )
            except Exception:
                self.client = None

    def is_available(self) -> bool:
        """Check if Gemini client is configured and available."""
        return self.client is not None

    def _build_config(self, model_name: str, json_output: bool = False) -> Any:
        """Build fast GenerateContentConfig with minimal thinking latency."""
        from google.genai import types

        model_lower = model_name.lower()
        thinking_cfg = None
        if any(tag in model_lower for tag in ("gemini-3.7", "gemini-3.8")):
            # 3.7/3.8 reject MINIMAL with 400 INVALID_ARGUMENT; LOW is the fastest supported level
            thinking_cfg = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
        elif "gemini-3" in model_lower:
            thinking_cfg = types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
        elif "gemini-2.5" in model_lower:
            thinking_cfg = types.ThinkingConfig(thinking_budget=0)

        kwargs: Dict[str, Any] = {"max_output_tokens": 1024}
        if thinking_cfg is not None:
            kwargs["thinking_config"] = thinking_cfg
        if json_output:
            kwargs["response_mime_type"] = "application/json"
        return types.GenerateContentConfig(**kwargs)

    def _generate_with_retry(self, prompt: str, json_output: bool = False) -> Tuple[Optional[str], Optional[str]]:
        """Try primary Gemini model, failing over to fallback Flash models on 503/504/404."""
        if self.client is None:
            return None, "Gemini not configured"

        models_to_try = list(dict.fromkeys([self.model_name, *self.FALLBACK_MODELS]))
        last_error: Optional[str] = None
        for idx, candidate_model in enumerate(models_to_try):
            config = self._build_config(candidate_model, json_output=json_output)
            try:
                response = self.client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=config,
                )
                if response and response.text:
                    self.last_model_used = candidate_model
                    return response.text.strip(), None
                last_error = f"{candidate_model} returned an empty response"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"[:200]
                is_failover = any(
                    tok in last_error
                    for tok in ("504", "503", "429", "DEADLINE_EXCEEDED", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "Timeout", "404", "NOT_FOUND")
                )
                if is_failover and idx < len(models_to_try) - 1:
                    time.sleep(0.5)
                    continue
                break
        return None, last_error

    def explain_pair(
        self,
        user_input: str,
        user_sentiment: Dict[str, Any],
        match_rec: Dict[str, Any],
        uplift_rec: Dict[str, Any],
    ) -> Tuple[str, str, Optional[str]]:
        """Generate both explanations in one Gemini JSON call to halve latency and avoid 504 timeouts."""
        if self.client is not None:
            prompt = (
                "You are an empathetic Music & NLP specialist explaining two song recommendations.\n\n"
                f"User's Statement: \"{user_input}\"\n"
                f"Detected Sentiment: {user_sentiment['label']} (polarity {user_sentiment['compound']:+.2f})\n\n"
                f"1. Mood Matching Song: {match_rec['song_name']} by {match_rec['artist_name']}\n"
                f"   Category: {match_rec['emotion_category']}\n"
                f"   Lyric Keywords: {', '.join(match_rec['words'])}\n"
                f"   Matched Themes: {', '.join(match_rec.get('matched_keywords', [])) or 'General emotional alignment'}\n\n"
                f"2. Mood Uplifting Song: {uplift_rec['song_name']} by {uplift_rec['artist_name']}\n"
                f"   Category: {uplift_rec['emotion_category']}\n"
                f"   Uplifting Role: {uplift_rec['uplifting_role']}\n"
                f"   Lyric Keywords: {', '.join(uplift_rec['words'])}\n\n"
                'Return ONLY a JSON object with keys "mood_match" and "mood_uplift". '
                "Each value must be a warm, conversational 1-2 paragraph explanation connecting the user's words to the song's themes and goal."
            )
            text, err = self._generate_with_retry(prompt, json_output=True)
            if text and err is None:
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
                try:
                    parsed = json.loads(cleaned)
                    m_txt = str(parsed.get("mood_match", "")).strip()
                    u_txt = str(parsed.get("mood_uplift", "")).strip()
                    if m_txt and u_txt:
                        return m_txt, u_txt, None
                    err = "Gemini JSON missing mood_match/mood_uplift"
                except Exception as exc:
                    err = f"Invalid Gemini JSON: {exc}"[:200]
        else:
            err = "Gemini not configured"

        return (
            self._rule_based_fallback(user_sentiment, match_rec, "Mood Matching"),
            self._rule_based_fallback(user_sentiment, uplift_rec, "Mood Uplifting"),
            err,
        )

    def explain(
        self,
        user_input: str,
        user_sentiment: Dict[str, Any],
        song_rec: Dict[str, Any],
        goal_type: str,
    ) -> Tuple[str, Optional[str]]:
        """Return (explanation, error). error is None only when Gemini produced the text."""
        if self.client is not None:
            prompt = (
                f"You are an empathetic, insightful Music & NLP specialist explaining a song recommendation.\n\n"
                f"User's Statement: \"{user_input}\"\n"
                f"Detected Sentiment: Polarity Score {user_sentiment['compound']:.2f} "
                f"({user_sentiment['label']})\n"
                f"Recommendation Mode: {goal_type}\n"
                f"Recommended Song: {song_rec['song_name']} by {song_rec['artist_name']}\n"
                f"Song Emotional Category: {song_rec['emotion_category']}\n"
                f"Song Lyrical Keywords: {', '.join(song_rec['words'])}\n"
                f"Song Uplifting Role: {song_rec['uplifting_role']}\n"
                f"Matched Themes: {', '.join(song_rec.get('matched_keywords', [])) or 'General emotional alignment'}\n\n"
                f"Instructions: Write a warm, concise explanation (1-2 short paragraphs) addressing the user. "
                f"Explain why this specific song was chosen for their emotional state, how the lyrics/themes relate "
                f"to what they said, and how listening to it will fulfill the {goal_type.lower()} goal."
            )
            text, err = self._generate_with_retry(prompt, json_output=False)
            if text and err is None:
                return text, None
        else:
            err = "Gemini not configured"

        return self._rule_based_fallback(user_sentiment, song_rec, goal_type), err

    def _rule_based_fallback(
        self,
        user_sentiment: Dict[str, Any],
        song_rec: Dict[str, Any],
        goal_type: str,
    ) -> str:
        """Deterministic explanation fallback when LLM API is offline or unconfigured."""
        comp = user_sentiment["compound"]
        matched = song_rec.get("matched_keywords", [])
        matched_str = f"notably relating to '{', '.join(matched)}'" if matched else "across its emotional themes"
        song_label = f"'{song_rec['song_name']}' by {song_rec['artist_name']}"

        if goal_type == "Mood Matching":
            return (
                f"Your input reflects a {user_sentiment['label'].lower()} sentiment with a polarity valence of {comp:+.2f}. "
                f"We recommend {song_label} because it directly mirrors your current state ({song_rec['emotion_category']}). "
                f"The song's core lyric keywords ({', '.join(song_rec['words'])}) share strong semantic alignment with your words, {matched_str}. "
                f"Listening to this track provides emotional validation and a grounded space to process how you are feeling."
            )
        return (
            f"Starting from your current {user_sentiment['label'].lower()} sentiment ({comp:+.2f}), "
            f"we recommend {song_label} to serve an uplifting role. "
            f"This track focuses on {song_rec['emotion_category']} with a target polarity of {song_rec['mean_polarity']:+.2f}. "
            f"Its purpose is {song_rec['uplifting_role'].lower()} "
            f"By immersing yourself in lyric themes like {', '.join(song_rec['words'])}, this song helps shift your emotional momentum toward comfort, resilience, or positive energy."
        )


class SentimentSongRecommender:
    """NLP pipeline combining VADER sentiment, TF-IDF cosine similarity, and Gemini reasoning."""

    def __init__(
        self,
        csv_path: Path = DEFAULT_CSV_PATH,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.csv_path = csv_path
        self.profiles_df = build_song_profiles(csv_path)
        self._song_records = self.profiles_df.to_dict("records")

        self.vader = SentimentIntensityAnalyzer()
        self.tfidf = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b",
        )
        self.song_tfidf_matrix = self.tfidf.fit_transform(self.profiles_df["semantic_text"].tolist())
        self.explainer = GeminiExplainer(api_key=api_key, model_name=model_name)

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of user text using NLTK VADER."""
        scores = self.vader.polarity_scores(text)
        compound = scores["compound"]
        label = "Positive" if compound >= 0.05 else ("Negative" if compound <= -0.05 else "Neutral")
        return {
            "compound": compound,
            "pos": scores["pos"],
            "neg": scores["neg"],
            "neu": scores["neu"],
            "label": label,
        }

    def compute_semantic_similarity(self, text: str) -> np.ndarray:
        """Compute cosine similarity between user input and all song semantic profiles."""
        return cosine_similarity(self.tfidf.transform([text]), self.song_tfidf_matrix).flatten()

    def find_matched_keywords(self, text: str, song_words: List[str]) -> List[str]:
        """Return lyric keywords sharing a Porter stem with a user token (sadness -> sad, but good != go)."""
        stems = {_stem(t) for t in re.findall(r"\w+", text.lower())}
        return [w for w in song_words if _stem(w.lower()) in stems]

    def recommend(self, user_input: str) -> Dict[str, Any]:
        """Return Mood Matching and Mood Uplifting recommendations with NLP metrics and reasoning."""
        if not user_input or not user_input.strip():
            raise ValueError("User input text cannot be empty.")

        user_sent = self.analyze_sentiment(user_input)
        similarities = self.compute_semantic_similarity(user_input)
        user_polarity = user_sent["compound"]
        user_stems = {_stem(t) for t in re.findall(r"\w+", user_input.lower())}

        target_uplift_polarity = 0.50 if user_polarity < -0.05 else (0.55 if user_polarity <= 0.20 else 0.65)

        candidates = []
        for idx, row in enumerate(self._song_records):
            song_polarity = float(row["mean_polarity"])
            pos_ratio = float(row["pos_ratio"])
            sem_sim = float(similarities[idx])
            matched_kw = [w for w in row["words"] if _stem(w.lower()) in user_stems]

            polarity_alignment = max(0.0, 1.0 - (abs(user_polarity - song_polarity) / 2.0))
            match_score = (0.45 * polarity_alignment) + (0.55 * sem_sim) + (0.08 * min(len(matched_kw), 3))

            target_alignment = max(0.0, 1.0 - (abs(target_uplift_polarity - song_polarity) / 1.5))
            if song_polarity < 0.0:
                uplift_score = 0.1 * max(0.0, 1.0 + song_polarity) + (0.1 * sem_sim)
            else:
                uplift_score = (
                    (0.45 * target_alignment)
                    + (0.25 * pos_ratio)
                    + (0.30 * sem_sim)
                    + (0.04 * min(len(matched_kw), 2))
                )

            candidates.append({
                "song_name": row["song_name"],
                "artist_name": row["artist_name"],
                "mean_polarity": row["mean_polarity"],
                "emotion_category": row["emotion_category"],
                "uplifting_role": row["uplifting_role"],
                "words": row["words"],
                "matched_keywords": matched_kw,
                "semantic_similarity": round(sem_sim, 4),
                "match_score": round(match_score, 4),
                "uplift_score": round(uplift_score, 4),
            })

        match_ranked = sorted(candidates, key=lambda x: x["match_score"], reverse=True)
        top_match = match_ranked[0]

        uplift_ranked = sorted(candidates, key=lambda x: x["uplift_score"], reverse=True)
        top_uplift = uplift_ranked[0]
        if top_uplift["song_name"] == top_match["song_name"]:
            for cand in uplift_ranked[1:]:
                if cand["mean_polarity"] >= 0.15 or user_polarity >= 0.30:
                    top_uplift = cand
                    break

        match_explanation, uplift_explanation, raw_err = self.explainer.explain_pair(
            user_input, user_sent, top_match, top_uplift
        )
        llm_used = raw_err is None
        llm_error = raw_err if self.explainer.is_available() else None

        return {
            "user_input": user_input,
            "sentiment": user_sent,
            "mood_match": {**top_match, "explanation": match_explanation},
            "mood_uplift": {**top_uplift, "explanation": uplift_explanation},
            "all_ranked_matching": match_ranked[:3],
            "all_ranked_uplifting": uplift_ranked[:3],
            "llm_used": llm_used,
            "llm_error": llm_error,
            "llm_model": self.explainer.last_model_used,
        }


if __name__ == "__main__":
    recommender = SentimentSongRecommender()
    result = recommender.recommend("I feel so exhausted and sad today, everything is falling apart.")
    print(f"\nInput: {result['user_input']}\nSentiment: {result['sentiment']}")
    print(f"\n[Mood Matching] {result['mood_match']['song_name']} by {result['mood_match']['artist_name']}\n{result['mood_match']['explanation']}")
    print(f"\n[Mood Uplifting] {result['mood_uplift']['song_name']} by {result['mood_uplift']['artist_name']}\n{result['mood_uplift']['explanation']}")
