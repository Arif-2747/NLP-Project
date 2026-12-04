"""
Interactive CLI entrypoint for the Sentiment-Based Song Recommender.
Supports both interactive loop mode and one-shot `--text` queries.
"""

import argparse
import sys
from typing import Dict, Any, Optional

from src.recommender import SentimentSongRecommender


def format_recommendation(result: Dict[str, Any]) -> str:
    """Format recommendation output cleanly for terminal display."""
    sent = result["sentiment"]
    match = result["mood_match"]
    uplift = result["mood_uplift"]
    if result["llm_used"]:
        engine = f"Gemini LLM ({result['llm_model']})"
    elif result.get("llm_error"):
        engine = f"Deterministic NLP Fallback (Gemini failed: {result['llm_error']})"
    else:
        engine = "Deterministic NLP Fallback"

    lines = [
        "",
        "=" * 72,
        f"INPUT       : {result['user_input']}",
        f"SENTIMENT   : {sent['label']} (compound: {sent['compound']:+.2f} | pos: {sent['pos']:.2f}, neu: {sent['neu']:.2f}, neg: {sent['neg']:.2f})",
        f"EXPLAINER   : {engine}",
        "-" * 72,
        f"[1] MOOD MATCHING : {match['song_name']} — {match['artist_name']}",
        f"    Category      : {match['emotion_category']} (mean polarity: {match['mean_polarity']:+.2f})",
        f"    NLP Scores    : match={match['match_score']:.3f} | tfidf_sim={match['semantic_similarity']:.3f}",
        f"    Keywords      : {', '.join(match['words'])}",
        f"    Matched Words : {', '.join(match['matched_keywords']) if match['matched_keywords'] else 'None (semantic & valence match)'}",
        f"    Reasoning     : {match['explanation']}",
        "-" * 72,
        f"[2] MOOD UPLIFTING: {uplift['song_name']} — {uplift['artist_name']}",
        f"    Category      : {uplift['emotion_category']} (mean polarity: {uplift['mean_polarity']:+.2f})",
        f"    Uplift Role   : {uplift['uplifting_role']}",
        f"    NLP Scores    : uplift={uplift['uplift_score']:.3f} | tfidf_sim={uplift['semantic_similarity']:.3f}",
        f"    Keywords      : {', '.join(uplift['words'])}",
        f"    Reasoning     : {uplift['explanation']}",
        "=" * 72,
        "",
    ]
    return "\n".join(lines)


def run_cli(text: Optional[str] = None) -> int:
    """Run CLI in one-shot mode if `text` is provided, else start interactive prompt."""
    if text is not None and not text.strip():
        print("Error: --text input cannot be empty.", file=sys.stderr)
        return 1

    recommender = SentimentSongRecommender()

    if text is not None:
        result = recommender.recommend(text)
        print(format_recommendation(result))
        return 0

    print("Sentiment-Based Song Recommender (CLI)")
    print("Describe how you feel in plain English, or type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("Your mood > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            return 0

        if not user_input:
            print("Please enter a sentence describing your mood.")
            continue

        result = recommender.recommend(user_input)
        print(format_recommendation(result))


def main() -> int:
    parser = argparse.ArgumentParser(description="Sentiment-Based Song Recommender CLI")
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Optional natural language mood statement for one-shot recommendation.",
    )
    args = parser.parse_args()
    return run_cli(args.text)


if __name__ == "__main__":
    raise SystemExit(main())
