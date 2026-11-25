# Graph Report - C:\Users\arifi\OneDrive\Desktop\MDXB\Sem 7\NLP\Project  (2026-11-25)

## Corpus Check
- Corpus is ~8,180 words - fits in a single context window. You may not need a graph.

## Summary
- 121 nodes · 195 edges · 10 communities (9 shown, 1 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 22 edges (avg confidence: 0.84)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Interactive CLI & Frontend Verification|Interactive CLI & Frontend Verification]]
- [[_COMMUNITY_Dataset Preprocessing & Song Profiles|Dataset Preprocessing & Song Profiles]]
- [[_COMMUNITY_Gemini LLM Explanation Layer|Gemini LLM Explanation Layer]]
- [[_COMMUNITY_NLP Recommender Engine & Tests|NLP Recommender Engine & Tests]]
- [[_COMMUNITY_NLP Scoring & Dependency Stack|NLP Scoring & Dependency Stack]]
- [[_COMMUNITY_Streamlit Web Frontend|Streamlit Web Frontend]]
- [[_COMMUNITY_Song Mood Catalog & Dataset|Song Mood Catalog & Dataset]]
- [[_COMMUNITY_Project Engineering Log & Guidelines|Project Engineering Log & Guidelines]]
- [[_COMMUNITY_Source Package Init|Source Package Init]]

## God Nodes (most connected - your core abstractions)
1. `SentimentSongRecommender` - 15 edges
2. `GeminiExplainer` - 14 edges
3. `lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` - 12 edges
4. `TestRecommender` - 11 edges
5. `build_song_profiles()` - 10 edges
6. `requirements.txt Dependency Manifest` - 10 edges
7. `run_cli()` - 8 edges
8. `load_raw_dataset()` - 8 edges
9. `Mood Uplifting Dual-Goal Ranking` - 8 edges
10. `README Project Documentation` - 7 edges

## Surprising Connections (you probably didn't know these)
- `google-genai (>=1.0.0, verified 2.10.0)` --conceptually_related_to--> `GeminiExplainer`  [INFERRED]
  requirements.txt → src/recommender.py
- `Sentiment Valence Spectrum Visualization` --conceptually_related_to--> `render_spectrum()`  [INFERRED]
  README.md → app.py
- `lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` --shares_data_with--> `load_raw_dataset()`  [INFERRED]
  README.md → src/preprocess.py
- `lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` --shares_data_with--> `build_song_profiles()`  [INFERRED]
  README.md → src/preprocess.py
- `Architectural Pivot: Hybrid Classical NLP + Gemini-Only LLM Reasoning` --rationale_for--> `GeminiExplainer`  [EXTRACTED]
  CHAT_HISTORY.md → src/recommender.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Two-Stage Hybrid NLP & Gemini Reasoning Pipeline** — readme_hybrid_pipeline, src_preprocess, readme_vader_sentiment, readme_tfidf_cosine_similarity, src_recommender, src_recommender_geminiexplainer, readme_deterministic_nlp_fallback [EXTRACTED 1.00]
- **Five-Stage Guided Project Engineering Lifecycle** — chat_history_karpathy_guidelines, chat_history_context_engineering, chat_history_stage_1_discovery, chat_history_stage_2_preprocessing, chat_history_stage_3_recommender, chat_history_stage_4_frontend, chat_history_stage_5_documentation [EXTRACTED 1.00]
- **Eight Canonical Song Mood & Uplifting Archetypes** — readme_lyric_dataset, readme_song_someone_like_you, readme_song_fix_you, readme_song_stronger, readme_song_clair_de_lune, readme_song_eye_of_the_tiger, readme_song_happy, readme_song_weightless, readme_song_uptown_funk [EXTRACTED 1.00]

## Communities (10 total, 1 thin omitted)

### Community 0 - "Interactive CLI & Frontend Verification"
Cohesion: 0.14
Nodes (13): Stage 4 Static Type & Python 3.13/3.15 Diagnostics Resolution, Stage 4: Interactive Frontend (Streamlit App & CLI), format_recommendation(), main(), Any, Interactive CLI entrypoint for the Sentiment-Based Song Recommender. Supports bo, Format recommendation output cleanly for terminal display., Run CLI in one-shot mode if `text` is provided, else start interactive prompt. (+5 more)

### Community 1 - "Dataset Preprocessing & Song Profiles"
Cohesion: 0.19
Nodes (12): DataFrame, Two-Stage Hybrid NLP + Gemini Pipeline, README Project Documentation, build_song_profiles(), load_raw_dataset(), Path, Data preprocessing module for Song Sentiment & Emotion Recommendation. Processes, Load the raw CSV dataset and validate column structure. (+4 more)

### Community 2 - "Gemini LLM Explanation Layer"
Cohesion: 0.15
Nodes (10): Deterministic Rule-Based NLP Explanation Fallback, Mood Matching Dual-Goal Ranking, GeminiExplainer, Any, Analyze sentiment of user text using NLTK VADER.                  Returns:, End-to-end recommendation returning both Mood Matching and Mood Uplifting recomm, Handles LLM-powered emotional reasoning using Google Gemini API., Check if Gemini client is configured and available. (+2 more)

### Community 3 - "NLP Recommender Engine & Tests"
Cohesion: 0.13
Nodes (7): pytest (>=8.0.0, verified 9.1.1), Path, Main NLP Pipeline combining VADER sentiment analysis, TF-IDF cosine similarity,, Extract lyric keywords explicitly mentioned or rooted in user text., SentimentSongRecommender, Test suite for core NLP recommender engine and Gemini explainer fallback., TestRecommender

### Community 4 - "NLP Scoring & Dependency Stack"
Cohesion: 0.13
Nodes (14): ndarray, Environment Configuration (.env & .env.example), Gemini LLM Reasoning Layer (gemini-3.8-flash), TF-IDF Vectorizer (1-2 n-grams) + Cosine Similarity, NLTK VADER SentimentIntensityAnalyzer & Local nltk_data Lexicon, google-genai (>=1.0.0, verified 2.10.0), requirements.txt Dependency Manifest, nltk (>=3.9.0, verified 3.9.4) (+6 more)

### Community 5 - "Streamlit Web Frontend"
Cohesion: 0.20
Nodes (13): get_recommender(), main(), _polarity_to_percent(), Streamlit Frontend for the Sentiment-Based Song Recommender. Warm editorial aest, Cache the TF-IDF and VADER pipeline; re-init only when session API key changes., Map [-1.0, +1.0] polarity score to [2%, 98%] horizontal bar position., Render HTML valence spectrum comparing user input and both recommended tracks., Render an editorial recommendation card for Mood Matching or Mood Uplifting. (+5 more)

### Community 6 - "Song Mood Catalog & Dataset"
Cohesion: 0.40
Nodes (10): lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords), Mood Uplifting Dual-Goal Ranking, Song: Clair de Lune (Calm / Tranquil / Peaceful, +0.40), Song: Eye of the Tiger (Drive / Motivation / Triumph, +0.43), Song: Fix You (Grief / Healing & Comfort, +0.00), Song: Happy (Pure Joy / Cheerful / Playful, +0.50), Song: Someone Like You (Sadness / Heartbreak, -0.23), Song: Stronger (Resilience / Overcoming Adversity, +0.27) (+2 more)

### Community 7 - "Project Engineering Log & Guidelines"
Cohesion: 0.25
Nodes (9): Backend-First Delivery & Natural Language Input Scope Decision, Context Engineering Collection (Staged Pipelines, Signal-to-Noise), CHAT_HISTORY.md Engineering Log (MDXB Sem 7 NLP), Architectural Pivot: Hybrid Classical NLP + Gemini-Only LLM Reasoning, Andrej Karpathy Guidelines (Simplicity First, Surgical Changes, Goal-Driven), Stage 1: Discovery & Problem Alignment, Stage 2: Data Preprocessing & Song Profile Construction, Stage 3: Core NLP Engine & Gemini LLM Layer (+1 more)

## Knowledge Gaps
- **5 isolated node(s):** `Path`, `ndarray`, `Mood Matching Dual-Goal Ranking`, `Song: Someone Like You (Sadness / Heartbreak, -0.23)`, `Sentiment Valence Spectrum Visualization`
  These have ≤1 connection - possible missing edges or undocumented components.
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SentimentSongRecommender` connect `NLP Recommender Engine & Tests` to `Interactive CLI & Frontend Verification`, `Dataset Preprocessing & Song Profiles`, `Gemini LLM Explanation Layer`, `NLP Scoring & Dependency Stack`, `Streamlit Web Frontend`?**
  _High betweenness centrality (0.303) - this node is a cross-community bridge._
- **Why does `GeminiExplainer` connect `Gemini LLM Explanation Layer` to `Dataset Preprocessing & Song Profiles`, `NLP Recommender Engine & Tests`, `NLP Scoring & Dependency Stack`, `Project Engineering Log & Guidelines`?**
  _High betweenness centrality (0.173) - this node is a cross-community bridge._
- **Why does `build_song_profiles()` connect `Dataset Preprocessing & Song Profiles` to `NLP Recommender Engine & Tests`, `Song Mood Catalog & Dataset`?**
  _High betweenness centrality (0.112) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `SentimentSongRecommender` (e.g. with `Any` and `SentimentSongRecommender`) actually correct?**
  _`SentimentSongRecommender` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `GeminiExplainer` (e.g. with `google-genai (>=1.0.0, verified 2.10.0)` and `TestRecommender`) actually correct?**
  _`GeminiExplainer` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` (e.g. with `build_song_profiles()` and `load_raw_dataset()`) actually correct?**
  _`lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `TestRecommender` (e.g. with `GeminiExplainer` and `SentimentSongRecommender`) actually correct?**
  _`TestRecommender` has 2 INFERRED edges - model-reasoned connections that need verification._