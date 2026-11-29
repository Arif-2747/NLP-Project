# Sentiment-Based Song Recommender System (NLP + Gemini LLM)

An interpretable Natural Language Processing (NLP) project that analyzes a user's free-form emotional text input, recommends songs for both **Mood Matching** and **Mood Uplifting**, and explains the emotional connection using Google Gemini (with a deterministic NLP fallback).

---

## 1. Architecture Overview

The system follows a two-stage hybrid pipeline:

1. **Classical NLP Core (`src/preprocess.py`, `src/recommender.py`)**
   - **Data Profile Builder**: Aggregates `lyric_words_meaning.csv` (4,864 rows, 880 user sessions) into **125 canonical song mood profiles** across **102 artists**, covering **691 unique lyric word-meaning pairs** (polarity scores from `-0.9` to `+0.9`) and dynamically deriving each song's emotion category and uplifting role from its polarity distribution.
   - **Sentiment Scoring**: Uses **NLTK VADER** (`SentimentIntensityAnalyzer`) with a self-contained local `nltk_data/` lexicon to extract `compound`, `pos`, `neu`, and `neg` scores.
   - **Semantic Similarity**: Uses **Scikit-learn `TfidfVectorizer`** (English stopwords, 1–2 n-grams) + **Cosine Similarity** to match user phrasing against song names, artist names, derived emotion categories, and lyric meanings.
   - **Dual-Goal Ranking**:
     - **Mood Matching**: Combines valence proximity (`0.45`) with TF-IDF semantic similarity (`0.55`) and direct lyric keyword overlap.
     - **Mood Uplifting**: Dynamically targets positive valence (`+0.50` to `+0.65`) weighted by positive lyric ratio, target valence alignment, and topical relevance, always selecting a complementary positive track.

2. **LLM Reasoning Layer (`GeminiExplainer` in `src/recommender.py`)**
   - Reads `GEMINI_API_KEY` and `GEMINI_MODEL` (default: `gemini-3.8-flash`) from `.env` via `python-dotenv`.
   - Prompts the **`google-genai`** SDK with the user's input, extracted VADER sentiment, matched lyric themes, and target recommendation goal to generate empathetic, context-aware reasoning.
   - Automatically falls back to deterministic rule-based NLP explanations if the API key is missing or offline.

---

## 2. Dataset & Emotion Spectrum Summary

The 125 songs span `mean_polarity` values from `-0.78` (*Zombie* by The Cranberries) to `+0.65` (*Feeling Good* by Nina Simone, *I Gotta Feeling* by Black Eyed Peas, *Fly Me to the Moon* by Frank Sinatra):

| Mean Polarity Range | Derived Emotion Category | Song Count | Example Tracks |
| :--- | :--- | :---: | :--- |
| `<= -0.35` | Deep Sorrow / Heavy Melancholy | 17 | *Zombie* (The Cranberries), *Back to Black* (Amy Winehouse), *Hurt* (Johnny Cash) |
| `-0.35` to `-0.10` | Melancholy / Reflective Sadness | 31 | *Rolling in the Deep* (Adele), *Someone Like You* (Adele) |
| `-0.10` to `+0.15` | Bittersweet / Emotional Arc & Balanced | 38 | *Fix You* (Coldplay), *Creep* (Radiohead), *Hello* (Adele) |
| `+0.15` to `+0.40` | Hopeful / Resilient Drive | 17 | *Stronger* (Kanye West), *Imagine* (John Lennon) |
| `> +0.40` | Warm / Optimistic & Joyful Energy | 22 | *Eye of the Tiger* (Survivor), *Happy* (Pharrell Williams), *Levitating* (Dua Lipa), *Feeling Good* (Nina Simone) |

---

## 3. Project Structure

```text
Project/
├── .env                         # Local Gemini API key & model config (git-ignored)
├── .env.example                 # Template for .env configuration
├── .streamlit/config.toml       # Streamlit light editorial theme
├── .vscode/settings.json        # Workspace Python interpreter & test settings
├── pyrightconfig.json           # Pyright/BasedPyright config pointing to .venv
├── requirements.txt             # Python dependencies
├── lyric_words_meaning.csv      # Raw annotated lyric sentiment dataset (125 songs)
├── nltk_data/                   # Local VADER lexicon archive for offline use
├── src/
│   ├── __init__.py
│   ├── preprocess.py            # Dataset validation & song profile construction
│   └── recommender.py           # VADER + TF-IDF ranking & GeminiExplainer
├── tests/
│   ├── __init__.py
│   ├── test_preprocess.py       # Dataset & profile unit tests
│   ├── test_recommender.py      # Sentiment, TF-IDF, ranking & fallback tests
│   └── test_frontend.py         # CLI & Streamlit AppTest verification
├── app.py                       # Streamlit web application
├── main.py                      # Interactive & one-shot CLI entrypoint
├── CHAT_HISTORY.md              # Timestamped development conversation log
└── README.md                    # Project documentation
```

---

## 4. Setup & Configuration

### Step 1: Python Environment
The workspace includes a `.venv` configured for Python 3.13 (`--system-site-packages`). If setting up fresh on another machine:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Configure Gemini API Key in `.env`
Copy `.env.example` to `.env` (already created in the project root) and add your key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash
```

> If `GEMINI_API_KEY` is left as the placeholder or omitted, the system continues working normally using deterministic NLP explanations.

---

## 5. Running the Application

### Streamlit Web App
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Features:
- Free-form mood input plus 4 one-click sample mood prompts.
- Real-time VADER telemetry (`label`, `compound`, `pos`/`neu`/`neg`) and horizontal **Sentiment Valence Spectrum**.
- Side-by-side **Mood Matching** and **Mood Uplifting** cards with matched lyric tags and Gemini reasoning.
- Sidebar diagnostics, session-only Gemini API key override, and full top-3 score breakdown tables.

### Command-Line Interface (CLI)
One-shot query:
```powershell
.\.venv\Scripts\python.exe main.py --text "I feel exhausted and sad today, everything is falling apart."
```

Interactive loop:
```powershell
.\.venv\Scripts\python.exe main.py
```

---

## 6. Running Tests

Run all 13 unit and frontend tests (`unittest` or `pytest`):

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests -v
```
or
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
