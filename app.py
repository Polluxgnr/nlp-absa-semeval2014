"""Streamlit demo: aspect-based sentiment analysis of product and restaurant reviews.

Run:  streamlit run app.py
"""

from __future__ import annotations

import html
import io
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from src.inference import ABSAPipeline, aggregate

COLORS = {"positive": "#1d7a4a", "negative": "#b3362c", "neutral": "#7a6f5f"}
EXAMPLES = {
    "laptops": [
        "The battery life is amazing but the screen is too dim and support never answered.",
        "Boot time is super fast, around anywhere from 35 seconds to 1 minute.",
        "I wish the keyboard had a backlight, otherwise the build quality is excellent.",
        "It came with Windows 8 installed and a 500GB hard drive.",
        "Not the cheapest machine, but the trackpad is far better than on my old Dell.",
    ],
    "restaurants": [
        "The food was delicious but the waiter was rude and we waited an hour.",
        "Great sushi, reasonable prices, though the place is a bit noisy.",
        "We had the pasta and a bottle of wine.",
        "Never again. Overpriced and the staff ignored us.",
        "The decor is not special at all but their food and amazing prices make up for it.",
    ],
}

st.set_page_config(page_title="ABSA review analyser", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def get_pipeline(domain: str, prefer: str) -> ABSAPipeline:
    """Load the pipeline once per (domain, system) and keep it in Streamlit's cache."""
    return ABSAPipeline(domain, prefer)


def highlight(text: str, aspects) -> str:
    """HTML with every aspect coloured by its polarity."""
    out, last = [], 0
    for a in sorted(aspects, key=lambda a: a.start):
        out.append(html.escape(text[last:a.start]))
        conf = max(a.probs.values()) if a.probs else 1.0
        out.append(f'<span style="background:{COLORS[a.polarity]};color:#fff;padding:2px 6px;border-radius:5px" '
                   f'title="{a.polarity} ({conf:.0%})">{html.escape(text[a.start:a.end])}'
                   f'<sub style="font-size:0.7em"> {a.polarity[:3]} {conf:.0%}</sub></span>')
        last = a.end
    out.append(html.escape(text[last:]))
    return f'<div style="font-size:1.15rem;line-height:2.2">{"".join(out)}</div>'


# ------------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
domain = st.sidebar.radio("Domain", ["laptops", "restaurants"], help="Each domain has its own trained model.")
prefer = st.sidebar.radio("System", ["transformer", "baseline"],
                          help="The transformer is used when a trained joint model exists; otherwise the baseline loads.")
pipe = get_pipeline(domain, prefer)
size = pipe.model_size()
st.sidebar.markdown(f"**Model:** {pipe.name}")
st.sidebar.metric("Parameters", f"{size['parameters']:,}")
st.sidebar.metric("Size", f"{size['megabytes']} MB")

st.title("Aspect-based sentiment analysis")
st.caption("Finds the product features a review talks about and the opinion on each one. "
           "Trained on SemEval-2014 Task 4 (laptop and restaurant reviews, English).")

tab1, tab2, tab3 = st.tabs(["Analyse a review", "Analyse many reviews", "About the model"])

# ------------------------------------------------------------- single review
with tab1:
    ex = st.selectbox("Example inputs", ["(write your own)"] + EXAMPLES[domain])
    text = st.text_area("Review", value="" if ex == "(write your own)" else ex, height=110, max_chars=2000,
                        placeholder="Type or paste one review in English...")
    if st.button("Analyse", type="primary"):
        try:
            res = pipe.analyze(text)
        except ValueError as err:
            st.error(str(err))
            st.stop()
        for w in res.warnings:
            st.warning(w)
        c1, c2, c3 = st.columns(3)
        c1.metric("Aspects found", len(res.aspects))
        c2.metric("Inference time", f"{res.millis:.0f} ms")
        c3.metric("Implicit categories", len(res.categories) if domain == "restaurants" else "n/a")
        st.markdown(highlight(res.text, res.aspects), unsafe_allow_html=True)
        if res.aspects:
            df = pd.DataFrame([{"aspect": a.term, "polarity": a.polarity, **a.probs} for a in res.aspects])
            st.dataframe(df, hide_index=True, width="stretch")
            long = df.melt(id_vars=["aspect"], value_vars=["negative", "neutral", "positive"],
                           var_name="class", value_name="probability")
            st.plotly_chart(px.bar(long, x="probability", y="aspect", color="class", orientation="h",
                                   color_discrete_map=COLORS, range_x=[0, 1], title="Confidence per aspect"),
                            width="stretch")
            st.session_state["last"] = res
        if res.categories:
            st.subheader("Implicit aspects (categories)")
            st.dataframe(pd.DataFrame(res.categories), hide_index=True)

    res = st.session_state.get("last")
    if res and res.aspects:
        st.subheader("Why this polarity?")
        choice = st.selectbox("Explain the aspect", [f"{a.term} ({a.start})" for a in res.aspects])
        a = res.aspects[[f"{x.term} ({x.start})" for x in res.aspects].index(choice)]
        t0 = time.perf_counter()
        imp = pipe.explain(res.text, (a.start, a.end))
        st.caption(f"Occlusion: each word is removed in turn and the drop in the '{a.polarity}' probability "
                   f"is measured ({len(imp)} extra passes, {1000 * (time.perf_counter() - t0):.0f} ms). "
                   "Green bars support the prediction, red bars push against it.")
        dfi = pd.DataFrame(imp, columns=["word", "importance"])
        dfi["position"] = [f"{i:02d} {w}" for i, w in enumerate(dfi["word"])]
        fig = px.bar(dfi, x="position", y="importance", color=dfi["importance"] > 0,
                     color_discrete_map={True: COLORS["positive"], False: COLORS["negative"]})
        fig.update_layout(showlegend=False, xaxis_title=None)
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------- many reviews
with tab2:
    st.write("Paste one review per line, or upload a .txt (one per line) or .csv file with a `review` column.")
    up = st.file_uploader("File", type=["txt", "csv"])
    pasted = st.text_area("Reviews", value="\n".join(EXAMPLES[domain]), height=160)
    if st.button("Build the dashboard"):
        try:
            if up is not None and up.name.endswith(".csv"):
                df_in = pd.read_csv(up)
                if "review" not in df_in.columns:
                    st.error("The CSV needs a column named `review`.")
                    st.stop()
                reviews = df_in["review"].astype(str).tolist()
            elif up is not None:
                reviews = io.StringIO(up.getvalue().decode("utf-8", errors="replace")).read().splitlines()
            else:
                reviews = pasted.splitlines()
        except Exception as err:  # malformed upload
            st.error(f"Could not read the file: {err}")
            st.stop()
        reviews = [r for r in (x.strip() for x in reviews) if r][:500]
        if not reviews:
            st.error("No review to analyse.")
            st.stop()
        bar = st.progress(0.0)
        results, t0 = [], time.perf_counter()
        for i, r in enumerate(reviews):
            try:
                results.append(pipe.analyze(r))
            except ValueError:  # empty or letter-free lines are skipped, not fatal
                continue
            finally:
                bar.progress((i + 1) / len(reviews))
        rows = aggregate(results)
        st.success(f"{len(results)} reviews analysed in {time.perf_counter() - t0:.1f} s.")
        if rows:
            agg = pd.DataFrame(rows)
            top = agg.head(15).melt(id_vars=["aspect"], value_vars=["positive", "neutral", "negative"],
                                    var_name="polarity", value_name="count")
            st.plotly_chart(px.bar(top, x="count", y="aspect", color="polarity", orientation="h",
                                   color_discrete_map=COLORS, title="Most discussed aspects"),
                            width="stretch")
            st.dataframe(agg.drop(columns=["examples"]), hide_index=True, width="stretch")
            st.download_button("Download the summary (CSV)", agg.to_csv(index=False), "aspect_summary.csv")

# --------------------------------------------------------------------- about
with tab3:
    st.markdown("""
**Task.** Aspect-based sentiment analysis (SemEval-2014 Task 4): extract aspect terms
(*battery life*, *waiter*) and classify the sentiment toward each one (positive, negative, neutral).
For restaurants, a category model also finds *implicit* aspects (food, service, price, ambience,
anecdotes) that are judged without being named.

**Systems compared.** Lexicon and feature-based taggers, VADER and TF-IDF classifiers (baselines);
transformer models for extraction, aspect-aware polarity and a joint multi-task model sharing one encoder.

**Explanations.** Occlusion: remove a word, measure how the probability of the predicted class changes.

**Limits.** English only, trained on 2014 reviews of two domains; struggles with sarcasm,
comparisons and neutral aspects (see the error analysis in the report).
""")
