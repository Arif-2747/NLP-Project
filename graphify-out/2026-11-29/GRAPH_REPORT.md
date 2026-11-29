# Graph Report - Project  (2026-11-29)

## Corpus Check
- 14 files · ~106,018 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 190 nodes · 262 edges · 15 communities (14 shown, 1 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 22 edges (avg confidence: 0.84)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `361da9a3`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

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
- [[_COMMUNITY_Community 10|Community 10]]
- [[_COMMUNITY_Community 11|Community 11]]
- [[_COMMUNITY_Community 12|Community 12]]
- [[_COMMUNITY_Community 13|Community 13]]
- [[_COMMUNITY_Community 14|Community 14]]

## God Nodes (most connected - your core abstractions)
1. `SentimentSongRecommender` - 15 edges
2. `GeminiExplainer` - 14 edges
3. `lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` - 12 edges
4. `build_song_profiles()` - 11 edges
5. `TestRecommender` - 11 edges
6. `Sentiment-Based Song Recommender System (NLP Project)` - 11 edges
7. `requirements.txt Dependency Manifest` - 10 edges
8. `run_cli()` - 8 edges
9. `load_raw_dataset()` - 8 edges
10. `Mood Uplifting Dual-Goal Ranking` - 8 edges

## Surprising Connections (you probably didn't know these)
- `google-genai (>=1.0.0, verified 2.10.0)` --conceptually_related_to--> `GeminiExplainer`  [INFERRED]
  requirements.txt → src/recommender.py
- `Sentiment Valence Spectrum Visualization` --conceptually_related_to--> `render_spectrum()`  [INFERRED]
  README.md → app.py
- `lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` --shares_data_with--> `load_raw_dataset()`  [INFERRED]
  README.md → src/preprocess.py
- `lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` --shares_data_with--> `build_song_profiles()`  [INFERRED]
  README.md → src/preprocess.py
- `Gemini LLM Reasoning Layer (gemini-3.8-flash)` --references--> `GeminiExplainer`  [EXTRACTED]
  README.md → src/recommender.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Two-Stage Hybrid NLP & Gemini Reasoning Pipeline** — readme_hybrid_pipeline, src_preprocess, readme_vader_sentiment, readme_tfidf_cosine_similarity, src_recommender, src_recommender_geminiexplainer, readme_deterministic_nlp_fallback [EXTRACTED 1.00]
- **Five-Stage Guided Project Engineering Lifecycle** — chat_history_karpathy_guidelines, chat_history_context_engineering, chat_history_stage_1_discovery, chat_history_stage_2_preprocessing, chat_history_stage_3_recommender, chat_history_stage_4_frontend, chat_history_stage_5_documentation [EXTRACTED 1.00]
- **Eight Canonical Song Mood & Uplifting Archetypes** — readme_lyric_dataset, readme_song_someone_like_you, readme_song_fix_you, readme_song_stronger, readme_song_clair_de_lune, readme_song_eye_of_the_tiger, readme_song_happy, readme_song_weightless, readme_song_uptown_funk [EXTRACTED 1.00]

## Communities (15 total, 1 thin omitted)

### Community 0 - "Interactive CLI & Frontend Verification"
Cohesion: 0.14
Nodes (14): CHAT_HISTORY.md Engineering Log (MDXB Sem 7 NLP), Stage 4: Interactive Frontend (Streamlit App & CLI), Stage 5: Final Documentation & Academic Wrap-Up, format_recommendation(), main(), Any, Interactive CLI entrypoint for the Sentiment-Based Song Recommender. Supports bo, Format recommendation output cleanly for terminal display. (+6 more)

### Community 1 - "Dataset Preprocessing & Song Profiles"
Cohesion: 0.15
Nodes (15): Backend-First Delivery & Natural Language Input Scope Decision, Andrej Karpathy Guidelines (Simplicity First, Surgical Changes, Goal-Driven), Stage 2: Data Preprocessing & Song Profile Construction, DataFrame, build_song_profiles(), _classify_emotion_profile(), load_raw_dataset(), Path (+7 more)

### Community 2 - "Gemini LLM Explanation Layer"
Cohesion: 0.13
Nodes (12): ndarray, Mood Matching Dual-Goal Ranking, Any, Main NLP Pipeline combining VADER sentiment analysis, TF-IDF cosine similarity,, Analyze sentiment of user text using NLTK VADER.          Returns:             D, Compute cosine similarity between user input and all song semantic profiles., Extract lyric keywords explicitly mentioned or rooted in user text., End-to-end recommendation returning both Mood Matching and Mood Uplifting recomm (+4 more)

### Community 3 - "NLP Recommender Engine & Tests"
Cohesion: 0.12
Nodes (11): Architectural Pivot: Hybrid Classical NLP + Gemini-Only LLM Reasoning, Stage 3: Core NLP Engine & Gemini LLM Layer, Deterministic Rule-Based NLP Explanation Fallback, Two-Stage Hybrid NLP + Gemini Pipeline, numpy (>=1.26.0, verified 2.5.0), pytest (>=8.0.0, verified 9.1.1), GeminiExplainer, Core NLP Recommendation Engine & Gemini LLM Explanation Layer. Combines VADER se (+3 more)

### Community 4 - "NLP Scoring & Dependency Stack"
Cohesion: 0.15
Nodes (13): Stage 4 Static Type & Python 3.13/3.15 Diagnostics Resolution, Environment Configuration (.env & .env.example), Gemini LLM Reasoning Layer (gemini-3.8-flash), TF-IDF Vectorizer (1-2 n-grams) + Cosine Similarity, NLTK VADER SentimentIntensityAnalyzer & Local nltk_data Lexicon, Python 3.13 .venv & Pyright Configuration, google-genai (>=1.0.0, verified 2.10.0), requirements.txt Dependency Manifest (+5 more)

### Community 5 - "Streamlit Web Frontend"
Cohesion: 0.20
Nodes (13): get_recommender(), main(), _polarity_to_percent(), Streamlit Frontend for the Sentiment-Based Song Recommender. Warm editorial aest, Cache the TF-IDF and VADER pipeline; re-init only when session API key changes., Map [-1.0, +1.0] polarity score to [2%, 98%] horizontal bar position., Render HTML valence spectrum comparing user input and both recommended tracks., Render an editorial recommendation card for Mood Matching or Mood Uplifting. (+5 more)

### Community 6 - "Song Mood Catalog & Dataset"
Cohesion: 0.30
Nodes (12): Context Engineering Collection (Staged Pipelines, Signal-to-Noise), Stage 1: Discovery & Problem Alignment, lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords), Mood Uplifting Dual-Goal Ranking, Song: Clair de Lune (Calm / Tranquil / Peaceful, +0.40), Song: Eye of the Tiger (Drive / Motivation / Triumph, +0.43), Song: Fix You (Grief / Healing & Comfort, +0.00), Song: Happy (Pure Joy / Cheerful / Playful, +0.50) (+4 more)

### Community 7 - "Project Engineering Log & Guidelines"
Cohesion: 0.08
Nodes (25): 1. Hybrid Pipeline Architecture, 2. Implementation Plan for Stage 3, 🤖 Assistant Response, 🤖 Assistant Response, 🤖 Assistant Response, 🤖 Assistant Response, 🤖 Assistant Response, 🤖 Assistant Response (+17 more)

### Community 10 - "Community 10"
Cohesion: 0.17
Nodes (11): 1. Architecture Overview, 2. Dataset & Emotion Spectrum Summary, 3. Project Structure, 4. Setup & Configuration, 5. Running the Application, 6. Running Tests, Command-Line Interface (CLI), Sentiment-Based Song Recommender System (NLP + Gemini LLM) (+3 more)

### Community 11 - "Community 11"
Cohesion: 0.22
Nodes (9): 1. What Was Built:, 2. Verification Results:, 🤖 Assistant Response, Confirmation Request, Live Pipeline Verification Examples:, Plan for Stage 4: Interactive Frontend Interface, Stage 3 Complete: Core NLP Engine & Gemini LLM Reasoning Layer, Turn 5: Confirmation of Gemini API & Stage 3 Implementation (+1 more)

### Community 12 - "Community 12"
Cohesion: 0.25
Nodes (8): Architectural Design & NLP Approach (Karpathy Guidelines: Simplicity First), 🤖 Assistant Response, Proposed Multi-Stage Roadmap, Questions for Confirmation (Stage 1), Song Mood & Theme Breakdown:, Stage 1: Workspace & Dataset Discovery Findings, Turn 1: Project Initiation & Dataset Discovery (Stage 1), 👤 User Request

### Community 13 - "Community 13"
Cohesion: 0.25
Nodes (8): 🤖 Assistant Response, Confirmation Request, Generated Song Profiles:, Plan for Stage 3: Core NLP Recommendation Engine, Stage 2 Complete: Data Preprocessing & Song Profile Construction, Turn 2: Scope Confirmation & Data Preprocessing (Stage 2), 👤 User Request, What Was Built:

### Community 14 - "Community 14"
Cohesion: 0.50
Nodes (3): Answer, Q: Trace each and everything possible across the project graph, Source Nodes

## Knowledge Gaps
- **52 isolated node(s):** `Path`, `ndarray`, `Complete Conversation & Stage-by-Stage Engineering Log`, `👤 User Request`, `🤖 Assistant Response` (+47 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SentimentSongRecommender` connect `Gemini LLM Explanation Layer` to `Interactive CLI & Frontend Verification`, `Dataset Preprocessing & Song Profiles`, `NLP Recommender Engine & Tests`, `Streamlit Web Frontend`?**
  _High betweenness centrality (0.124) - this node is a cross-community bridge._
- **Why does `GeminiExplainer` connect `NLP Recommender Engine & Tests` to `Dataset Preprocessing & Song Profiles`, `Gemini LLM Explanation Layer`, `NLP Scoring & Dependency Stack`?**
  _High betweenness centrality (0.071) - this node is a cross-community bridge._
- **Why does `Sentiment-Based Song Recommender System (NLP Project)` connect `Project Engineering Log & Guidelines` to `Community 11`, `Community 12`, `Community 13`?**
  _High betweenness centrality (0.062) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `SentimentSongRecommender` (e.g. with `Any` and `SentimentSongRecommender`) actually correct?**
  _`SentimentSongRecommender` has 3 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `GeminiExplainer` (e.g. with `google-genai (>=1.0.0, verified 2.10.0)` and `TestRecommender`) actually correct?**
  _`GeminiExplainer` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` (e.g. with `build_song_profiles()` and `load_raw_dataset()`) actually correct?**
  _`lyric_words_meaning (1).csv Dataset (5,522 rows, 1,000 sessions, 44 keywords)` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `TestRecommender` (e.g. with `GeminiExplainer` and `SentimentSongRecommender`) actually correct?**
  _`TestRecommender` has 2 INFERRED edges - model-reasoned connections that need verification._