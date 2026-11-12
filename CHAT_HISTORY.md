# Project Conversation & Progress Log

**Project**: Sentiment-Based Song Recommender System (NLP Project)  
**Date**: November 12, 2026  
**Guidelines Followed**: `karpathy-guidelines` & `context-engineering-collection`  
**Dataset**: `lyric_words_meaning (1).csv` (5,522 rows, 8 songs, 44 unique lyric-meaning pairs)  

---

## Turn 1: Initial Discovery & Problem Formulation (Stage 1)

### User Request
> Go thorugh all the file in this folder and help create a NLP project where the user will give the sentiment and the system should recommend a song.  
> Ask me to confirm at each and every stage. Use /karpathy-guidelines and /context-engineering-collection skills for this task.  
> Do not use the context window limit or the 5 hour limit for this task.

### Assistant Response (Stage 1 Discovery)
I have thoroughly inspected all the files in the workspace and reviewed both the **Karpathy Guidelines** (Think before coding, Simplicity first, Surgical changes, Goal-driven execution) and the **Context Engineering Collection** (staged pipelines, signal-to-noise ratio, transparent evaluation).

---

### Stage 1: Workspace & Dataset Discovery Findings

There are currently two files in the workspace:
1. `README.md` – Minimal starter file containing `"Hello"`.
2. `lyric_words_meaning (1).csv` – **5,522 rows**, 6 columns:
   - `User_ID`: 1,000 distinct synthetic user sessions (`U1` to `U1000`).
   - `Song_Name`: **8 unique songs**, each associated with 105 to 143 users.
   - `Word` & `Meaning`: Exactly **44 unique lyric keywords** with human-annotated semantic meanings (4 to 6 words per song).
   - `Polarity_Score`: Normalized sentiment score ranging from $-0.9$ to $+0.9$.
   - `Word_Sentiment`: Categorical sentiment (`Positive`, `Negative`, `Neutral`).

#### Song Mood & Theme Breakdown:

| Song Name | Key Lyric Themes / Words | Polarity Profile | Emotional Vibe |
| :--- | :--- | :--- | :--- |
| **Someone Like You** | heartbreak, regret, goodbye, memories, love, wish | $-0.9$ to $+0.5$ (Avg: $-0.28$) | Heartbreak / Grief / Melancholy |
| **Fix You** | tears, lost, tired, light, home, fix | $-0.7$ to $+0.7$ (Avg: $+0.00$) | Comforting / Healing / Hope through pain |
| **Clair de Lune** | moonlight, calm, dream, night | $+0.1$ to $+0.6$ (Avg: $+0.40$) | Peaceful / Gentle / Contemplative |
| **Weightless** | weightless, relax, breathe, ambient | $+0.2$ to $+0.7$ (Avg: $+0.53$) | Deep relaxation / Anti-anxiety / Zen |
| **Eye of the Tiger** | fight, survivor, rival, rise, glory, hungry | $-0.2$ to $+0.8$ (Avg: $+0.43$) | Motivational / Workout / Determined |
| **Stronger** | stronger, kill, work, better, faster, ego | $-0.6$ to $+0.8$ (Avg: $+0.27$) | Resilience / Overcoming adversity / Drive |
| **Happy** | happy, sunshine, clap, free, truth, down | $-0.3$ to $+0.9$ (Avg: $+0.55$) | Joyful / Cheerful / Upbeat |
| **Uptown Funk** | funk, hot, dance, party, fresh, believe | $+0.4$ to $+0.8$ (Avg: $+0.65$) | High-energy / Celebration / Swagger |

---

### Architectural Design & NLP Approach (Karpathy Guidelines: Simplicity First)

For an academic NLP project (MDXB Sem 7 NLP), we want an interpretable, robust, and verifiable pipeline:

1. **User Sentiment & Semantic Analysis**:
   - The user inputs natural text describing how they feel (e.g. *"I'm going through a rough breakup and feeling hopeless"* or *"Ready to smash my morning workout"*).
   - **VADER / NLTK Sentiment Intensity Analyzer** calculates the valence / compound polarity score ($-1.0$ to $+1.0$).
   - **TF-IDF Vectorizer + Cosine Similarity** computes semantic similarity between the user's sentence and the song keyword meanings.
2. **Recommendation & Explanation Engine**:
   - Blends sentiment alignment with semantic similarity to rank the songs.
   - Provides an **explainable recommendation** (e.g., *"Recommended 'Someone Like You' because your sentiment score is -0.75, matching lyric keywords: heartbreak, regret"*).

---

### Proposed Multi-Stage Roadmap

```
Stage 1: Discovery & Problem Alignment (Current)
   └── Verify: User confirms architecture, input mode, and recommendation strategy.
Stage 2: Data Preprocessing & Song Profile Construction
   └── Verify: Script generates clean, validated song profile representations.
Stage 3: Core NLP Engine (Sentiment Analysis + Semantic Matcher)
   └── Verify: Test suite verifying predictions across various emotional prompts.
Stage 4: Interactive Interface (CLI / Streamlit App)
   └── Verify: Interactive end-to-end testing with sample inputs.
Stage 5: Documentation & Academic Submission Polish (README, Architecture, Report)
   └── Verify: Comprehensive documentation and clean repo structure.
```

---

### Questions for Confirmation (Stage 1)

Before we start writing code in **Stage 2**, please confirm your preferences on the following:

1. **User Input Format**:
   - Would you like **Natural Language text input** (e.g., typing *"I feel so exhausted and sad today"*), **Discrete sentiment/mood selection** (e.g. picking *Sad*, *Happy*, *Energetic*), or a **Dual Mode** that supports both? *(Recommended: Dual Mode with free text prioritized for NLP credit)*.
2. **Recommendation Goal**:
   - **Mood Matching** (reflecting how the user feels: sad $\rightarrow$ sad song)?
   - **Mood Uplifting** (improving their mood: sad $\rightarrow$ comforting/relaxing/upbeat song)?
   - Or allow the user to choose their intent (e.g., *"Match my mood"* vs *"Lift my mood"*)?
3. **Delivery Interface**:
   - What interface would you prefer for the project?
     - Interactive **CLI** (terminal-based)?
     - A clean, modern **Streamlit Web App** (great for demo and presentation)?
     - Both a modular Python package (`.py`) + **Jupyter Notebook** (`.ipynb`)?

Once you confirm your choices, we will proceed directly to **Stage 2: Data Preprocessing & Song Profile Construction**.

---

## Turn 2: User Clarification & Stage 2 Execution

### User Request
> User input format - Natural Language text input (e.g., typing "I feel so exhausted and sad today")  
> Recommendation Goal - Mood matching + uplifting  
> Delivery Interface - lets first build the backend, test it then build the frontend

### Assistant Response (Stage 2 Complete)
### Stage 2 Complete: Data Preprocessing & Song Profile Construction

Following the **Karpathy Guidelines** (Goal-driven execution, verifiable checks, and zero speculative code), **Stage 2** has been implemented and verified.

#### What Was Built:
1. `src/preprocess.py`:
   - Loads and validates `lyric_words_meaning (1).csv`.
   - De-duplicates the 5,522 rows into the 44 canonical lyric word-meaning pairs across the 8 songs.
   - Computes statistical sentiment metrics (mean, min, max polarity, dominant sentiment) for each song.
   - Enriches each song with an emotional archetype, descriptive narrative, and uplifting role for dual-goal recommendations (*Mood Matching* vs. *Mood Uplifting*).
   - Generates a consolidated semantic corpus per song for TF-IDF / vector similarity in Stage 3.
2. `tests/test_preprocess.py`:
   - Automated unit test suite verifying schema, 8 songs, 44 unique words, and valid polarity ranges.
   - **Status**: Passed (`Ran 2 tests in 0.124s. OK`).

#### Generated Song Profiles:

| Song Name | Mean Polarity | Archetype Category | Uplifting Transition Role |
| :--- | :---: | :--- | :--- |
| **Someone Like You** | $-0.23$ | Sadness / Heartbreak | *Cathartic release* – acknowledges and processes heartbreak. |
| **Fix You** | $+0.00$ | Grief / Healing & Comfort | *Restorative comfort* – guides out of exhaustion with hope. |
| **Stronger** | $+0.27$ | Resilience / Overcoming Adversity | *Empowerment & grit* – turns pain into strength. |
| **Clair de Lune** | $+0.40$ | Calm / Tranquil / Peaceful | *Soothing & grounding* – quiets stress with gentle stillness. |
| **Eye of the Tiger** | $+0.43$ | Drive / Motivation / Triumph | *Adrenaline & focus* – ignites competitive motivation. |
| **Happy** | $+0.50$ | Pure Joy / Cheerful / Playful | *Instant elevation* – contagious optimism and cheer. |
| **Weightless** | $+0.53$ | Deep Relaxation / Stress Relief | *Anti-anxiety* – slows heart rate and dissolves tension. |
| **Uptown Funk** | $+0.65$ | Euphoric / Energetic / Party | *High energy & swagger* – celebration and dance groove. |

---

### Plan for Stage 3: Core NLP Recommendation Engine

In Stage 3, we will implement `src/recommender.py` and `tests/test_recommender.py`:
1. **Input NLP Pipeline**:
   - Accepts free-form natural language input (e.g., *"I feel so exhausted and sad today"*).
   - Computes text sentiment scores using **NLTK VADER** (`compound`, `pos`, `neg`, `neu`).
   - Extracts semantic features and computes cosine similarity against the song profiles using **Scikit-learn TF-IDF Vectorizer** (with NLTK stopword removal and n-grams).
2. **Dual-Goal Recommendation Logic**:
   - **Mode 1 (Mood Matching)**: Finds songs with minimum polarity distance and maximum semantic alignment to the user's current emotion.
   - **Mode 2 (Mood Uplifting)**: For negative/exhausted sentiment, routes to soothing relaxation (*Weightless* / *Clair de Lune*) or uplifting comfort/resilience (*Fix You* / *Stronger* / *Happy*). For positive sentiment, routes to euphoric energy (*Uptown Funk* / *Eye of the Tiger*).
   - **Explainability**: Outputs the reasoning behind the recommendation (matched keywords, sentiment delta, and lyrical meaning).
3. **Verification**: Automated test suite testing negative, positive, calm, and energetic prompts.

---

### Confirmation Request

Please confirm if you are happy with the Stage 2 results and ready for me to proceed with **Stage 3: Core NLP Engine Implementation & Testing**.

---

## Turn 3: Chat Export Request

### User Request
> Save this chat as a .md file

### Assistant Response
Saved the complete chat history into `CHAT_HISTORY.md` in the project root directory.

