import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from mmsr.data import RETRIEVAL_DIR, load_genres, load_tracks
from mmsr.retrieval import load_results
from mmsr.relevance import DEFINITIONS

# --- Page Config ---
st.set_page_config(
    page_title="MMSiR 2026 | Music Retrieval Explorer",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Clean Modern Styling ---
st.markdown("""
<style>
    .block-container { padding-top: 1.8rem; padding-bottom: 2rem; }
    .track-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 13px 16px;
        margin-bottom: 8px;
        background-color: rgba(128, 128, 128, 0.04);
    }
    .genre-pill {
        display: inline-block;
        padding: 2px 9px;
        margin: 2px 4px 2px 0;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .genre-match { background-color: #1db954; color: #ffffff; }
    .genre-other { background-color: rgba(128, 128, 128, 0.2); color: inherit; }
    .score-badge {
        float: right;
        font-size: 0.80rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
        background-color: rgba(29, 185, 84, 0.15);
        color: #1db954;
    }
</style>
""", unsafe_allow_html=True)

RESULTS_DIR = Path("results")
METRICS_DIR = RESULTS_DIR / "metrics"
SUMMARY_PATH = RESULTS_DIR / "summary.csv"

# --- Cached Data Loaders (Never recomputes similarities) ---
@st.cache_data
def get_dataset():
    tracks = load_tracks(RETRIEVAL_DIR)
    genres = load_genres(tracks.index, RETRIEVAL_DIR)
    has_album = "album" in tracks.columns
    labels = []
    for _, row in tracks.iterrows():
        album_val = str(row["album"]).strip() if has_album and pd.notna(row["album"]) else ""
        if album_val and album_val.lower() != "nan":
            labels.append(f"{row['artist']} — {row['song']}  [{album_val}]")
        else:
            labels.append(f"{row['artist']} — {row['song']}")
    return tracks, genres, labels

@st.cache_data
def get_systems():
    if not RESULTS_DIR.exists():
        return []
    return sorted([p.stem for p in RESULTS_DIR.glob("*.npz")])

@st.cache_data
def get_system_results(system_name):
    indices, scores, _ = load_results(RESULTS_DIR / f"{system_name}.npz")
    return indices, scores

@st.cache_data
def get_query_metrics(system_name, definition, k):
    path = METRICS_DIR / f"{system_name}_{definition}_k{k}.csv"
    if path.exists():
        return pd.read_csv(path, index_col="id")
    return None

@st.cache_data
def get_summary_table():
    if SUMMARY_PATH.exists():
        return pd.read_csv(SUMMARY_PATH)
    return None

def find_youtube_url(row):
    for col in ("url", "youtube_url"):
        if col in row.index and pd.notna(row[col]):
            val = str(row[col]).strip()
            if val.startswith("http"):
                return val
    return None

def format_meta_line(row, pop_label="Pop"):
    parts = []
    album_val = str(row.get("album", "")).strip() if pd.notna(row.get("album", None)) else ""
    if album_val and album_val.lower() != "nan":
        parts.append(f"Album: {album_val}")
    if "popularity" in row.index and pd.notna(row["popularity"]):
        parts.append(f"{pop_label}: {row['popularity']:.0f}")
    return " · ".join(parts)

def render_genres_html(query_genres, track_genres):
    if not track_genres:
        return "<span style='opacity:0.6;font-size:0.8rem;'>No genre tags</span>"
    html = []
    for g in sorted(track_genres, key=lambda x: (x not in query_genres, x)):
        css = "genre-match" if g in query_genres else "genre-other"
        html.append(f"<span class='genre-pill {css}'>{g}</span>")
    return "".join(html)

def render_system_column(system_name, query_id, query_pos, query_genres, k, definition, tracks, genres, summary_df):
    st.markdown(f"### 🔍 `{system_name}`")

    # 1. Per-query metrics (from results/metrics/<system>_<def>_k<k>.csv)
    metrics_df = get_query_metrics(system_name, definition, k)
    if metrics_df is not None and query_id in metrics_df.index:
        m = metrics_df.loc[query_id]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("P@k", f"{m['precision']:.3f}")
        c2.metric("R@k", f"{m['recall']:.3f}" if pd.notna(m["recall"]) else "N/A")
        c3.metric("MRR", f"{m['mrr']:.3f}")
        c4.metric("nDCG", f"{m['ndcg']:.3f}" if pd.notna(m["ndcg"]) else "N/A")
        c5.metric("Pop", f"{m['pop']:.1f}")
    else:
        st.caption(
            f"No precomputed CSV for `k={k}`, `{definition}`. "
            f"Run `python scripts/evaluate.py --k {k}` to show metrics."
        )

    # Optional system-level Coverage@k from summary.csv
    if summary_df is not None:
        sub = summary_df[
            (summary_df["system"] == system_name)
            & (summary_df["definition"] == definition)
            & (summary_df["k"] == k)
        ]
        if not sub.empty:
            cov = float(sub["coverage"].iloc[0])
            st.caption(f"System Coverage@{k}: **{cov:.3f}**")

    st.divider()

    # 2. Top-k retrieved tracks (from results/<system>.npz)
    indices, scores = get_system_results(system_name)
    top_idx = indices[query_pos, :k]
    top_scores = scores[query_pos, :k]

    for rank, (pos, score) in enumerate(zip(top_idx, top_scores), start=1):
        row = tracks.iloc[pos]
        g_html = render_genres_html(query_genres, genres.iloc[pos])
        meta_line = format_meta_line(row, pop_label="Pop")
        meta_html = (
            f"<div style='font-size:0.82rem; opacity:0.72; margin-bottom:6px;'>{meta_line}</div>"
            if meta_line else ""
        )

        st.markdown(f"""
        <div class="track-card">
            <span class="score-badge">sim: {score:.3f}</span>
            <div style="font-weight:600; font-size:0.98rem; margin-bottom:2px;">
                {rank}. {row['artist']} — {row['song']}
            </div>
            {meta_html}
            <div>{g_html}</div>
        </div>
        """, unsafe_allow_html=True)

        yt = find_youtube_url(row)
        if yt:
            with st.expander(f"▶ Play #{rank}: {row['song']}"):
                st.video(yt)
                st.markdown(f"[Open on YouTube]({yt})")

# --- Main App ---
st.title("💿 MMSiR 2026: Multimodal Music Retrieval")

try:
    tracks, genres, labels = get_dataset()
except Exception as e:
    st.error(f"Could not load dataset from `{RETRIEVAL_DIR}`: {e}")
    st.stop()

systems = get_systems()
if not systems:
    st.error("No `.npz` files found in `results/`. Run `python scripts/run_retrieval.py` first.")
    st.stop()

summary_df = get_summary_table()

# --- Sidebar Controls ---
with st.sidebar:
    st.title("🎛️ Controls")
    query_pos = st.selectbox(
        "Search artist, song, or album",
        options=range(len(labels)),
        format_func=lambda i: labels[i],
        index=0,
    )
    query_id = tracks.index[query_pos]
    query_track = tracks.iloc[query_pos]
    query_genres = genres.iloc[query_pos]

    k = st.select_slider("Number of results (k)", options=[5, 10, 20, 50, 100, 200], value=10)
    definition = st.selectbox(
        "Relevance definition (RQ1*)",
        options=list(DEFINITIONS.keys()),
        index=0,
    )

    st.divider()
    st.subheader("Systems")
    primary_sys = st.selectbox("Primary system", options=systems, index=0)
    compare = st.toggle("Compare two systems side by side", value=(len(systems) > 1))
    secondary_sys = None
    if compare and len(systems) > 1:
        secondary_sys = st.selectbox("Secondary system", options=systems, index=1)

    st.divider()
    st.caption("Green pills mark genres shared with the query track.")

# --- Query Track Banner ---
with st.container(border=True):
    q_left, q_right = st.columns([2.2, 1])
    with q_left:
        st.markdown("#### Now Querying")
        st.markdown(f"## {query_track['artist']} — {query_track['song']}")
        meta_line = format_meta_line(query_track, pop_label="Popularity")
        if meta_line:
            st.markdown(meta_line)
        st.markdown(render_genres_html(query_genres, query_genres), unsafe_allow_html=True)
    with q_right:
        q_yt = find_youtube_url(query_track)
        if q_yt:
            st.video(q_yt)

st.markdown("")

# --- Results Display ---
if compare and secondary_sys:
    col1, col2 = st.columns(2, gap="large")
    with col1:
        render_system_column(primary_sys, query_id, query_pos, query_genres, k, definition, tracks, genres, summary_df)
    with col2:
        render_system_column(secondary_sys, query_id, query_pos, query_genres, k, definition, tracks, genres, summary_df)
else:
    render_system_column(primary_sys, query_id, query_pos, query_genres, k, definition, tracks, genres, summary_df)
