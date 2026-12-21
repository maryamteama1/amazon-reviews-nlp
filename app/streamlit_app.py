import json
import os

import pandas as pd
import streamlit as st

# ta7ded masar el mashro3
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
TOPICS_DIR = os.path.join(PROJECT_ROOT, "topics")


@st.cache_data
def load_insights_data():
    # ta7mel natayeg el ta7lel
    summary_path = os.path.join(RESULTS_DIR, "member4_insights_summary.json")
    topics_path = os.path.join(TOPICS_DIR, "member4_bertopic_summary.csv")
    sample_path = os.path.join(RESULTS_DIR, "member4_flagged_sample.csv")

    summary = None
    if os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    topics_df = pd.read_csv(topics_path) if os.path.isfile(topics_path) else pd.DataFrame()
    sample_df = pd.read_csv(sample_path) if os.path.isfile(sample_path) else pd.DataFrame()
    return summary, topics_df, sample_df


def show_figure(filename, caption):
    path = os.path.join(FIGURES_DIR, filename)
    if os.path.isfile(path):
        st.image(path, caption=caption, width="stretch")


def render_live_tester_tab():
    st.subheader("Live Review Contradiction Tester")
    st.info("Placeholder for Member 2 (Live Tester tab using ContradictionDetector.predict).")


def render_batch_analyzer_tab():
    st.subheader("Batch CSV Contradiction Analyzer")
    st.info("Placeholder for Member 3 (Batch CSV Analyzer tab using ContradictionDetector.predict_batch).")


def render_dataset_insights_tab():
    st.subheader("Dataset Insights and Root-Cause Topics")
    summary, topics_df, sample_df = load_insights_data()

    if summary is None:
        st.error("Missing results/member4_insights_summary.json. Run notebook 04 first.")
        return

    # 3ard el KPIs el asasya
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Reviews Analyzed", f"{summary['total_reviews_analyzed']:,}")
    c2.metric("Flagged Contradictions", f"{summary['total_flagged']:,}", f"{summary['flagged_rate_pct']}%")
    c3.metric("Avg Star Gap (Delta)", f"{summary['avg_delta_flagged']:.2f}")
    c4.metric("Avg Risk Score", f"{summary['avg_risk_flagged']:.2f}")
    c5.metric("BERTopic Root Causes", str(summary["num_topics_discovered"]))

    st.caption(
        f"Thresholds -> tau_a: {summary['tau_a']} | thr_b: {summary['thr_b']} | "
        f"thr_hybrid: {summary['thr_hybrid']} | Outliers (-1): {summary['outlier_count']}"
    )

    st.divider()
    st.markdown("### Contradiction Patterns and Rating Gap")

    pattern_rows = []
    total_flagged = summary["total_flagged"]
    for name, count in summary["pattern_counts"].items():
        pct = round((count / total_flagged) * 100.0, 2) if total_flagged > 0 else 0.0
        pattern_rows.append({"Mismatch Pattern": name, "Flagged Reviews": count, "Share (%)": pct})
    st.dataframe(pd.DataFrame(pattern_rows), width="stretch", hide_index=True)

    # 3ard el charts el ma7foza
    g1, g2 = st.columns(2)
    with g1:
        show_figure("member4_contradiction_patterns.png", "Flagged Contradictions by Mismatch Pattern")
    with g2:
        show_figure("member4_rating_vs_expected.png", "Submitted Rating vs Expected Rating (r_hat)")

    st.divider()
    st.markdown("### BERTopic Root-Cause Discovery")

    g3, g4 = st.columns(2)
    with g3:
        show_figure("member4_bertopic_top_topics.png", "Top Root-Cause Topics in Flagged Reviews")
    with g4:
        show_figure("member4_topic_by_pattern.png", "Root-Cause Topics by Contradiction Pattern")

    if len(topics_df) > 0:
        cols = ["topic_name", "keywords", "count", "share_pct", "avg_risk", "avg_delta", "top_pattern"]
        st.dataframe(topics_df[[c for c in cols if c in topics_df.columns]], width="stretch", hide_index=True)

        # filter el topics w el amsela
        chosen = st.selectbox("Inspect a Root-Cause Topic:", topics_df["topic_name"].tolist(), key="m4_topic_inspect")
        row = topics_df[topics_df["topic_name"] == chosen].iloc[0]
        st.markdown(
            f"**Keywords:** {row['keywords']} | **Reviews:** {int(row['count'])} ({row['share_pct']}%) | "
            f"**Avg Risk:** {row['avg_risk']} | **Avg Delta:** {row['avg_delta']} | **Pattern:** {row['top_pattern']}"
        )
        for idx, col in enumerate(["sample_review_1", "sample_review_2"], start=1):
            if col in topics_df.columns and pd.notna(row[col]):
                st.info(f"Example {idx}: {row[col]}")

    st.divider()
    st.markdown("### Explore Real Flagged Contradictions")
    if len(sample_df) == 0:
        st.warning("No flagged sample found at results/member4_flagged_sample.csv.")
        return

    # 3ard el reviews el motanaqda
    f1, f2, f3, f4 = st.columns(4)
    sel_pat = f1.selectbox("Filter by Pattern", ["All"] + sorted(sample_df["pattern"].dropna().unique().tolist()), key="m4_filter_pattern")
    sel_top = f2.selectbox("Filter by Topic", ["All"] + sorted(sample_df["topic_name"].dropna().unique().tolist()), key="m4_filter_topic")
    sel_score = f3.selectbox("Submitted Rating", ["All", 1, 2, 3, 4, 5], key="m4_filter_score")
    min_risk = f4.slider("Minimum Risk Score", 0.50, 1.00, float(summary.get("thr_hybrid", 0.54)), 0.01, key="m4_filter_risk")

    filtered = sample_df[sample_df["risk"] >= min_risk]
    if sel_pat != "All":
        filtered = filtered[filtered["pattern"] == sel_pat]
    if sel_top != "All":
        filtered = filtered[filtered["topic_name"] == sel_top]
    if sel_score != "All":
        filtered = filtered[filtered["Score"] == int(sel_score)]

    st.write(f"Matching reviews in sample: {len(filtered)} of {len(sample_df)}")
    if len(filtered) == 0:
        st.info("No reviews match the selected filters.")
        return

    show_cols = [c for c in ["Score", "r_hat", "delta", "risk", "pattern", "topic_name", "Summary"] if c in filtered.columns]
    st.dataframe(filtered[show_cols], width="stretch", hide_index=True)

    for _, r in filtered.head(8).iterrows():
        title = f"{int(r['Score'])} Stars (Expected {float(r['r_hat']):.2f}) | {r['pattern']} | Risk: {float(r['risk']):.3f}"
        with st.expander(title):
            st.markdown(f"**Headline:** {r['Summary']}  \n**Topic:** {r['topic_name']}  \n**Explanation:** {r['explanation']}")
            st.write(str(r["light_clean_text"]))


def main():
    st.set_page_config(page_title="Amazon Reviews Contradiction Detection", layout="wide")
    st.title("Amazon Reviews: Rating-Sentiment Contradiction Detection")

    # tagheez el 3 tabs
    tab_live, tab_batch, tab_insights = st.tabs(["Live Tester", "Batch CSV Analyzer", "Dataset Insights"])
    with tab_live:
        render_live_tester_tab()
    with tab_batch:
        render_batch_analyzer_tab()
    with tab_insights:
        render_dataset_insights_tab()


if __name__ == "__main__":
    main()
