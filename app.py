"""
Streamlit Frontend for the Sentiment-Based Song Recommender.
Warm editorial aesthetic pairing classical NLP telemetry with Gemini LLM reasoning.
"""

import html
from typing import Optional
import pandas as pd
import streamlit as st

from src.recommender import SentimentSongRecommender

st.set_page_config(
    page_title="Mood & Lyric Song Recommender",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap');

:root {
    --bg-canvas: #F7F6F3;
    --bg-surface: #FFFFFF;
    --border-hairline: #EAEAEA;
    --ink-primary: #1F2421;
    --ink-secondary: #6C706B;
    --accent-solid: #111111;
    --pastel-red-bg: #FDEBEC;
    --pastel-red-fg: #9F2F2D;
    --pastel-green-bg: #EDF3EC;
    --pastel-green-fg: #346538;
    --pastel-blue-bg: #E1F3FE;
    --pastel-blue-fg: #1F6C9F;
    --pastel-yellow-bg: #FBF3DB;
    --pastel-yellow-fg: #956400;
}

.stApp {
    background-color: var(--bg-canvas);
    color: var(--ink-primary);
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    max-width: 980px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

section[data-testid="stSidebar"] {
    background-color: #FBFBFA;
    border-right: 1px solid var(--border-hairline);
}

.eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--ink-secondary);
    margin-bottom: 0.45rem;
}

.hero-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.6rem;
    font-weight: 500;
    line-height: 1.12;
    letter-spacing: -0.025em;
    color: var(--ink-primary);
    margin: 0 0 0.65rem 0;
}

.hero-subtitle {
    font-size: 1rem;
    line-height: 1.6;
    color: var(--ink-secondary);
    max-width: 660px;
    margin-bottom: 1.75rem;
}

.editorial-card {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 10px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 1rem;
}

.card-mode {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-secondary);
    margin-bottom: 0.35rem;
}

.song-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.85rem;
    font-weight: 500;
    line-height: 1.15;
    letter-spacing: -0.02em;
    color: var(--ink-primary);
    margin: 0 0 0.6rem 0;
}

.pill {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.04em;
    padding: 0.22rem 0.62rem;
    border-radius: 9999px;
    margin-right: 0.35rem;
    margin-bottom: 0.35rem;
}

.pill-neutral { background: #F1F0EC; color: #4A4D48; }
.pill-pos { background: var(--pastel-green-bg); color: var(--pastel-green-fg); }
.pill-neg { background: var(--pastel-red-bg); color: var(--pastel-red-fg); }
.pill-blue { background: var(--pastel-blue-bg); color: var(--pastel-blue-fg); }
.pill-amber { background: var(--pastel-yellow-bg); color: var(--pastel-yellow-fg); }

.meta-row {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--ink-secondary);
    padding: 0.65rem 0;
    border-top: 1px solid var(--border-hairline);
    border-bottom: 1px solid var(--border-hairline);
    margin: 0.85rem 0 1rem 0;
}

.reasoning-body {
    font-size: 0.95rem;
    line-height: 1.65;
    color: var(--ink-primary);
}

.telemetry-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 1.25rem 0 1rem 0;
}

.telemetry-cell {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 0.9rem 1rem;
}

.telemetry-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink-secondary);
    margin-bottom: 0.3rem;
}

.telemetry-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 500;
    color: var(--ink-primary);
}

.spectrum-wrap {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin-bottom: 1.25rem;
}

.spectrum-track {
    position: relative;
    height: 8px;
    background: #EFECE6;
    border-radius: 4px;
    margin: 1.1rem 0 0.75rem 0;
}

.spectrum-mid {
    position: absolute;
    left: 50%;
    top: -3px;
    width: 1px;
    height: 14px;
    background: #B8B5AD;
}

.spectrum-dot {
    position: absolute;
    top: -4px;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    transform: translateX(-50%);
    border: 2px solid #FFFFFF;
}

.stButton > button[kind="primary"] {
    background-color: var(--accent-solid);
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    padding: 0.55rem 1.25rem;
    font-weight: 500;
}

.stButton > button[kind="primary"]:hover {
    background-color: #2E3330;
    color: #FFFFFF;
}

.stButton > button[kind="secondary"] {
    background-color: var(--bg-surface);
    color: var(--ink-primary);
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    font-size: 0.84rem;
}

@media (max-width: 768px) {
    .telemetry-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""

SAMPLE_PROMPTS = {
    "Exhausted & sad": "I feel so exhausted and sad today, everything is falling apart.",
    "Anxious & overwhelmed": "I have so much work and anxiety, my heart is racing and I just need to breathe.",
    "Gym & motivated": "Getting ready to hit the gym, lift heavy, and conquer my goals!",
    "Celebratory & joyful": "I feel fantastic today, full of sunshine and ready to dance and celebrate!",
}


@st.cache_resource
def get_recommender(api_key_override: Optional[str]) -> SentimentSongRecommender:
    """Cache the TF-IDF and VADER pipeline; re-init only when session API key changes."""
    cleaned_key = api_key_override.strip() if api_key_override and api_key_override.strip() else None
    return SentimentSongRecommender(api_key=cleaned_key)


def _polarity_to_percent(val: float) -> float:
    """Map [-1.0, +1.0] polarity score to [2%, 98%] horizontal bar position."""
    clamped = max(-1.0, min(1.0, float(val)))
    return 2.0 + ((clamped + 1.0) / 2.0) * 96.0


def _sentiment_pill_class(label: str) -> str:
    if label == "Positive":
        return "pill-pos"
    if label == "Negative":
        return "pill-neg"
    return "pill-amber"


def render_spectrum(user_val: float, match_song: dict, uplift_song: dict) -> str:
    """Render HTML valence spectrum comparing user input and both recommended tracks."""
    u_pos = _polarity_to_percent(user_val)
    m_pos = _polarity_to_percent(match_song["mean_polarity"])
    up_pos = _polarity_to_percent(uplift_song["mean_polarity"])

    return f"""
    <div class="spectrum-wrap">
        <div class="telemetry-label">Sentiment Valence Spectrum (-1.0 Negative to +1.0 Positive)</div>
        <div class="spectrum-track">
            <div class="spectrum-mid"></div>
            <div class="spectrum-dot" style="left: {u_pos:.1f}%; background: #111111;" title="Your Input ({user_val:+.2f})"></div>
            <div class="spectrum-dot" style="left: {m_pos:.1f}%; background: #1F6C9F;" title="Mood Match: {html.escape(match_song['song_name'])} ({match_song['mean_polarity']:+.2f})"></div>
            <div class="spectrum-dot" style="left: {up_pos:.1f}%; background: #346538;" title="Mood Uplift: {html.escape(uplift_song['song_name'])} ({uplift_song['mean_polarity']:+.2f})"></div>
        </div>
        <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.75rem; font-family:'JetBrains Mono', monospace; font-size:0.74rem; color:#6C706B;">
            <span><span style="color:#111111;">&#9679;</span> Your Input: {user_val:+.2f}</span>
            <span><span style="color:#1F6C9F;">&#9679;</span> Match ({html.escape(match_song['song_name'])}): {match_song['mean_polarity']:+.2f}</span>
            <span><span style="color:#346538;">&#9679;</span> Uplift ({html.escape(uplift_song['song_name'])}): {uplift_song['mean_polarity']:+.2f}</span>
        </div>
    </div>
    """


def render_song_card(mode_label: str, rec: dict, accent_pill: str) -> str:
    """Render an editorial recommendation card for Mood Matching or Mood Uplifting."""
    matched_set = set(w.lower() for w in rec.get("matched_keywords", []))
    keyword_pills = []
    for word in rec["words"]:
        css = "pill-blue" if word.lower() in matched_set else "pill-neutral"
        suffix = " (matched)" if word.lower() in matched_set else ""
        keyword_pills.append(f'<span class="pill {css}">{html.escape(word)}{suffix}</span>')

    score_key = "match_score" if mode_label == "Mood Matching" else "uplift_score"
    score_val = rec[score_key]
    explanation_html = html.escape(rec["explanation"]).replace("\n\n", "<br><br>").replace("\n", "<br>")

    sub_badge = (
        html.escape(rec["emotion_category"])
        if mode_label == "Mood Matching"
        else html.escape(rec["uplifting_role"].split(" - ")[0])
    )

    return f"""
    <div class="editorial-card">
        <div class="card-mode">{html.escape(mode_label)}</div>
        <div class="song-title">{html.escape(rec['song_name'])}</div>
        <div style="font-size:0.9rem; color:#6C706B; margin:-0.3rem 0 0.7rem 0;">by {html.escape(rec['artist_name'])}</div>
        <div>
            <span class="pill {accent_pill}">{sub_badge}</span>
            <span class="pill pill-neutral">Polarity {rec['mean_polarity']:+.2f}</span>
        </div>
        <div class="meta-row">
            Rank Score: {score_val:.3f} &nbsp;|&nbsp; TF-IDF Similarity: {rec['semantic_similarity']:.3f}
        </div>
        <div style="margin-bottom: 0.9rem;">
            {''.join(keyword_pills)}
        </div>
        <div class="reasoning-body">{explanation_html}</div>
    </div>
    """


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "mood_input" not in st.session_state:
        st.session_state["mood_input"] = ""
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None

    # Sidebar: System telemetry & Gemini key status
    with st.sidebar:
        st.markdown('<div class="eyebrow">System Diagnostics</div>', unsafe_allow_html=True)
        api_override = st.text_input(
            "Gemini API Key (Session Override)",
            type="password",
            help="Optional override for this browser session. Leave blank to use GEMINI_API_KEY from .env.",
        )

        recommender = get_recommender(api_override)
        llm_active = recommender.explainer.is_available()
        model_label = html.escape(recommender.explainer.model_name)

        status_pill = (
            f'<span class="pill pill-pos">Gemini Active ({model_label})</span>'
            if llm_active
            else '<span class="pill pill-amber">Deterministic NLP Fallback</span>'
        )
        st.markdown(status_pill, unsafe_allow_html=True)
        st.caption(
            "When GEMINI_API_KEY is configured in `.env` or above, Gemini generates personalized emotional reasoning. "
            "Otherwise, structured NLP explanations run offline."
        )

        st.divider()
        num_songs = len(recommender.profiles_df)
        num_artists = int(recommender.profiles_df["artist_name"].nunique())
        num_meanings = int(recommender.profiles_df["num_words"].sum())
        st.markdown('<div class="eyebrow">Pipeline Specs</div>', unsafe_allow_html=True)
        st.markdown(
            "- **Sentiment**: NLTK VADER\n"
            "- **Semantics**: TF-IDF (1–2 ngrams) + Cosine\n"
            f"- **Corpus**: {num_songs} songs / {num_artists} artists / {num_meanings} lyric meanings\n"
            "- **Reasoning**: Google `google-genai`"
        )

        with st.expander(f"Inspect Song Profiles ({num_songs})"):
            display_df = recommender.profiles_df[
                ["song_name", "artist_name", "mean_polarity", "emotion_category"]
            ].copy()
            display_df.columns = ["Song", "Artist", "Polarity", "Category"]
            st.dataframe(display_df, hide_index=True, width="stretch")

    # Main Editorial Masthead
    st.markdown('<div class="eyebrow">NLP + Gemini Sentiment Recommender</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">Soundtrack for your state of mind</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">'
        "Describe how you are feeling in natural language. The NLP pipeline scores your emotional valence "
        "and matches lyric meanings across both <strong>Mood Matching</strong> and <strong>Mood Uplifting</strong> goals."
        "</p>",
        unsafe_allow_html=True,
    )

    # Sample Mood Quick-Selects
    st.markdown('<div class="eyebrow">Try a sample mood</div>', unsafe_allow_html=True)
    sample_cols = st.columns(len(SAMPLE_PROMPTS))
    for col, (label, prompt_text) in zip(sample_cols, SAMPLE_PROMPTS.items()):
        with col:
            if st.button(label, key=f"sample_{label}", width="stretch"):
                st.session_state["mood_input"] = prompt_text

    # Natural Language Input Box
    user_text = st.text_area(
        "How are you feeling right now?",
        key="mood_input",
        height=105,
        placeholder="Example: I feel drained after a long week and just need something comforting...",
    )

    analyze_clicked = st.button("Analyze mood & recommend", type="primary")

    if analyze_clicked:
        if not user_text or not user_text.strip():
            st.warning("Enter a sentence describing how you feel before analyzing.")
        else:
            with st.spinner("Analyzing sentiment and generating reasoning..."):
                st.session_state["last_result"] = recommender.recommend(user_text.strip())

    result = st.session_state.get("last_result")
    if result:
        sent = result["sentiment"]
        match = result["mood_match"]
        uplift = result["mood_uplift"]
        engine_label = html.escape(result.get("llm_model", "Gemini")) if result["llm_used"] else "NLP Fallback"

        # 1. NLP Telemetry Strip
        st.markdown(
            f"""
            <div class="telemetry-grid">
                <div class="telemetry-cell">
                    <div class="telemetry-label">Detected Sentiment</div>
                    <div class="telemetry-value"><span class="pill {_sentiment_pill_class(sent['label'])}">{html.escape(sent['label'])}</span></div>
                </div>
                <div class="telemetry-cell">
                    <div class="telemetry-label">VADER Compound</div>
                    <div class="telemetry-value">{sent['compound']:+.3f}</div>
                </div>
                <div class="telemetry-cell">
                    <div class="telemetry-label">Pos / Neu / Neg</div>
                    <div class="telemetry-value">{sent['pos']:.2f} / {sent['neu']:.2f} / {sent['neg']:.2f}</div>
                </div>
                <div class="telemetry-cell">
                    <div class="telemetry-label">Reasoning Layer</div>
                    <div class="telemetry-value">{engine_label}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Sentiment Valence Spectrum
        st.markdown(render_spectrum(sent["compound"], match, uplift), unsafe_allow_html=True)

        # 3. Side-by-Side Recommendation Cards
        col_left, col_right = st.columns(2, gap="medium")
        with col_left:
            st.markdown(render_song_card("Mood Matching", match, "pill-blue"), unsafe_allow_html=True)
        with col_right:
            st.markdown(render_song_card("Mood Uplifting", uplift, "pill-pos"), unsafe_allow_html=True)

        # 4. Transparent Ranking Breakdown
        with st.expander("Inspect NLP Ranking Breakdown (Top 3 per Goal)"):
            tab_m, tab_u = st.tabs(["Mood Matching Scores", "Mood Uplifting Scores"])
            with tab_m:
                df_m = pd.DataFrame(result["all_ranked_matching"])[
                    ["song_name", "artist_name", "emotion_category", "mean_polarity", "semantic_similarity", "match_score"]
                ]
                df_m.columns = ["Song", "Artist", "Category", "Mean Polarity", "TF-IDF Cosine Sim", "Match Score"]
                st.dataframe(df_m, hide_index=True, width="stretch")
            with tab_u:
                df_u = pd.DataFrame(result["all_ranked_uplifting"])[
                    ["song_name", "artist_name", "emotion_category", "mean_polarity", "semantic_similarity", "uplift_score"]
                ]
                df_u.columns = ["Song", "Artist", "Category", "Mean Polarity", "TF-IDF Cosine Sim", "Uplift Score"]
                st.dataframe(df_u, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
