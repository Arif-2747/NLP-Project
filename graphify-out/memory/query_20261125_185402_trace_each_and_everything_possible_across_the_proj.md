---
type: "query"
date: "2026-11-25T18:54:02.314249+00:00"
question: "Trace each and everything possible across the project graph"
contributor: "graphify"
source_nodes: ["SentimentSongRecommender", "GeminiExplainer", "build_song_profiles()", "load_raw_dataset()", "run_cli()", "app.py", "TestRecommender"]
---

# Q: Trace each and everything possible across the project graph

## Answer

Expanded from original query via vocab: [sentiment, recommender, gemini, explainer, preprocess, song, profiles, cli, streamlit]. Verified 121 nodes, 195 edges, 10 communities (118 nodes in main component, 3 package-init nodes separate). Zero bypasses found for VADER, TF-IDF, Gemini, or CSV loading. Audited all 22 inferred edges (18 valid cross-file links, 4 AST type-hint artifacts). Traced end-to-end paths from CSV to CLI/UI and .env to GeminiExplainer.

## Source Nodes

- SentimentSongRecommender
- GeminiExplainer
- build_song_profiles()
- load_raw_dataset()
- run_cli()
- app.py
- TestRecommender