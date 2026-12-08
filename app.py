# imports
import streamlit as st
import pandas as pd
from pathlib import Path
import altair as alt
import numpy as np
import joblib

# page settings
st.set_page_config(page_title="Clothing Fit Issue Detection", page_icon="👗", layout="wide")

BASE = Path(__file__).parent

FIT_ORDER = ["small", "fit", "large"]
FIT_COLORS = {"small": "#7A1F3D", "fit": "#F2C9D3", "large": "#7FA087"}
FIT_SCALE = alt.Scale(domain=FIT_ORDER, range=[FIT_COLORS[f] for f in FIT_ORDER])
DIMENSIONS = {"Garment type": "category_group", "Occasion": "rented for", "Body type": "body type"}


@st.cache_data
def load_data():
    df = pd.read_parquet(BASE / "data" / "rtr_app.parquet")
    return df

df = load_data()
MODEL_DIR = BASE / "models"


@st.cache_resource
def load_model():
    tfidf = joblib.load(MODEL_DIR / "tfidf.joblib")
    model = joblib.load(MODEL_DIR / "fit_model.joblib")
    results = pd.read_csv(MODEL_DIR / "model_results.csv")
    cm_path = MODEL_DIR / "confusion_matrix.csv"
    cm = pd.read_csv(cm_path, index_col=0) if cm_path.exists() else None
    return tfidf, model, results, cm


tfidf, model, results_df, cm_df = load_model()
VOCAB = np.array(tfidf.get_feature_names_out())
CLASSES = list(model.classes_)

# sidebar navigation
st.sidebar.title("👗 Fit Issue Detection")
page = st.sidebar.radio("Go to", ["Home", "Explore fit problems", "Why it doesn't fit", "Review tagger",
     "Data & preparation", "Model", "Limitations"])
st.sidebar.caption("Independent analysis of the public Rent the Runway research dataset. "
    "Not affiliated with or endorsed by Rent the Runway.")

# pages
if page == "Home":
    st.title("Clothing Fit Issue Detection")
    st.subheader("Find which items run small or large, and what customers say is wrong")

    small = (df["fit"] == "small").mean()
    large = (df["fit"] == "large").mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews analyzed", f"{len(df):,}")
    c2.metric("Items", f"{df['item_id'].nunique():,}")
    c3.metric("Ran small", f"{small * 100:.1f}%")
    c4.metric("Ran large", f"{large * 100:.1f}%")

    st.markdown(f"""
**Who this is for:** merchandising and product teams at an online clothing retailer.

**The problem:** about **{(small + large) * 100:.0f}%** of rentals did not fit. Poor fit leads to
lower ratings, returns, and lost customers, but the reasons are buried in thousands of reviews.

**What this tool does:**
- **Explore fit problems:** see which garment types, occasions, and body types have the most
  fit issues, and which items most often run small or large.
- **Why it doesn't fit:** see the words customers use when something runs small or large.
- **Review tagger:** paste any review and get a predicted fit label, useful for reviews that
  arrive without a fit rating.

**How to use it:** pick a page from the menu on the left. Each page explains what it shows.
""")

    st.info(
        f"Data: {len(df):,} Rent the Runway reviews written between "
        f"{df['review_date'].min():%B %Y} and {df['review_date'].max():%B %Y}."
    )

elif page == "Explore fit problems":
    st.title("Explore fit problems")
    st.write("Filter the reviews, then compare how often items ran small or large.")

    # --- Filters ---
    c1, c2, c3 = st.columns(3)
    groups = c1.multiselect("Garment type", sorted(df["category_group"].unique()))
    occasions = c2.multiselect("Occasion", sorted(df["rented for"].unique()))
    bodies = c3.multiselect("Body type", sorted(df["body type"].unique()))
    st.caption("Leave a filter empty to include everything.")

    # --- Apply filters ---
    sub = df
    if groups:
        sub = sub[sub["category_group"].isin(groups)]
    if occasions:
        sub = sub[sub["rented for"].isin(occasions)]
    if bodies:
        sub = sub[sub["body type"].isin(bodies)]

    # --- Handle no matches ---
    if sub.empty:
        st.warning("No reviews match these filters. Try removing one.")
        st.stop()

    # --- Summary numbers for the filtered reviews ---
    share = sub["fit"].value_counts(normalize=True).reindex(FIT_ORDER, fill_value=0)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reviews", f"{len(sub):,}")
    m2.metric("Fit", f"{share['fit'] * 100:.1f}%")
    m3.metric("Ran small", f"{share['small'] * 100:.1f}%")
    m4.metric("Ran large", f"{share['large'] * 100:.1f}%")

    # --- Compare fit problems across groups ---
    st.markdown("### Where do fit problems happen?")
    dim_label = st.radio("Compare across", list(DIMENSIONS), horizontal=True)
    dim = DIMENSIONS[dim_label]

    # Keep only groups with enough reviews to be reliable
    counts = sub.groupby(dim).size()
    keep = counts[counts >= 50].index

    by_dim = (sub[sub[dim].isin(keep)]
              .groupby(dim)["fit"].value_counts(normalize=True)
              .rename("share").reset_index())
    by_dim = by_dim[by_dim["fit"].isin(["small", "large"])]
    order = by_dim.groupby(dim)["share"].sum().sort_values(ascending=False).index.tolist()

    chart = (
        alt.Chart(by_dim)
        .mark_bar()
        .encode(
            y=alt.Y(f"{dim}:N", sort=order, title=None),
            x=alt.X("share:Q", stack="zero", axis=alt.Axis(format="%"),
                    title="Share of reviews with a poor fit"),
            color=alt.Color("fit:N",
                            scale=alt.Scale(domain=["small", "large"],
                                            range=[FIT_COLORS["small"], FIT_COLORS["large"]]),
                            title="Ran"),
            tooltip=[alt.Tooltip(f"{dim}:N", title=dim_label),
                     alt.Tooltip("fit:N", title="Ran"),
                     alt.Tooltip("share:Q", format=".1%", title="Share")],
        )
        .properties(height=max(200, 35 * len(order)),
                    title=f"Poor-fit rate by {dim_label.lower()} (groups with 50+ reviews)")
    )
    st.altair_chart(chart, use_container_width=True)

    # --- Items that need attention ---
    st.markdown("### Which items need attention?")
    c1, c2 = st.columns(2)
    direction = c1.radio("Show items that most often", ["run small", "run large"], horizontal=True)
    min_reviews = c2.slider("Minimum reviews per item", 10, 200, 30, step=10,
                            help="Items with few reviews can look extreme by chance.")
    target = "small" if direction == "run small" else "large"

    items = (sub.groupby("item_id")
                .agg(category=("category", "first"),
                     reviews=("fit", "size"),
                     pct_small=("fit", lambda s: (s == "small").mean()),
                     pct_large=("fit", lambda s: (s == "large").mean()),
                     avg_stars=("rating", lambda s: s.mean() / 2))
                .query("reviews >= @min_reviews")
                .sort_values(f"pct_{target}", ascending=False)
                .head(15))

    if items.empty:
        st.info("No items meet the minimum review count for these filters. Lower the slider.")
    else:
        st.dataframe(
            items.reset_index().rename(columns={
                "item_id": "Item ID", "category": "Category", "reviews": "Reviews",
                "pct_small": "% ran small", "pct_large": "% ran large", "avg_stars": "Avg stars"}),
            column_config={
                "% ran small": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                "% ran large": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                "Avg stars": st.column_config.NumberColumn(format="%.2f"),
            },
            hide_index=True, width="stretch",
        )

        # Read the actual reviews for one item
        pick = st.selectbox("Read reviews for an item", items.index.tolist())
        examples = sub[(sub["item_id"] == pick) & (sub["fit"] == target)].head(5)
        for _, r in examples.iterrows():
            st.markdown(f"> {r['text'][:600]}")

elif page == "Why it doesn't fit":
    st.title("Why it doesn't fit")
    st.markdown("The words below are the ones the model relies on most to tell fit labels apart. "
                "They show *how* customers describe a fit problem.")

    rows = []
    for label in ["small", "large"]:
        k = CLASSES.index(label)
        top = np.argsort(model.coef_[k])[-15:][::-1]
        rows += [{"fit": label, "term": VOCAB[i], "weight": model.coef_[k][i]} for i in top]
    words = pd.DataFrame(rows)

    c1, c2 = st.columns(2)
    for col, label, title in [(c1, "small", "Signals that an item runs small"),
                              (c2, "large", "Signals that an item runs large")]:
        d = words[words["fit"] == label]
        col.altair_chart(
            alt.Chart(d).mark_bar(color=FIT_COLORS[label])
            .encode(y=alt.Y("term:N", sort="-x", title=None),
                    x=alt.X("weight:Q", title="Model weight (higher = stronger signal)"))
            .properties(title=title, height=420),
            width="stretch",
        )

    st.markdown("### Search a word or phrase")
    st.markdown("See how often reviews that mention a word report each fit outcome.")
    phrase = st.text_input("Word or phrase", value="bust",
                           help='Try "bust", "length", "hips", "zip", "petite", "sized up".').strip().lower()

    if not phrase:
        st.info("Type a word or phrase above.")
    else:
        mask = df["text"].str.lower().str.contains(phrase, regex=False)
        n = int(mask.sum())
        if n == 0:
            st.warning(f'No reviews mention "{phrase}".')
        else:
            def share(d):
                return d["fit"].value_counts(normalize=True).reindex(FIT_ORDER, fill_value=0)
            comp = pd.DataFrame({
                "group": [f'Mentions "{phrase}"'] * 3 + ["All reviews"] * 3,
                "fit": FIT_ORDER * 2,
                "share": list(share(df[mask]).values) + list(share(df).values),
            })
            st.caption(f'{n:,} reviews mention "{phrase}".')
            st.altair_chart(
                alt.Chart(comp).mark_bar()
                .encode(y=alt.Y("group:N", title=None),
                        x=alt.X("share:Q", stack="normalize", axis=alt.Axis(format="%"),
                                title="Share of reviews"),
                        color=alt.Color("fit:N", scale=FIT_SCALE, sort=FIT_ORDER, title="Fit"),
                        order=alt.Order("fit_order:Q"),
                        tooltip=["fit:N", alt.Tooltip("share:Q", format=".1%")])
                .transform_calculate(fit_order="indexof(['small','fit','large'], datum.fit)")
                .properties(height=140, title=f'Fit outcomes when reviewers mention "{phrase}"'),
                width="stretch",
            )
            show = st.radio("Show example reviews that", ["ran small", "ran large", "fit"], horizontal=True)
            label = {"ran small": "small", "ran large": "large", "fit": "fit"}[show]
            ex = df[mask & (df["fit"] == label)].head(5)
            if ex.empty:
                st.info("No examples for this combination.")
            for _, r in ex.iterrows():
                st.markdown(f"> {r['text'][:600]}")

elif page == "Review tagger":
    st.title("Review tagger")
    st.markdown("Paste a customer review. The model predicts whether it describes an item that "
                "**ran small**, **fit**, or **ran large**, and shows which words drove the prediction. "
                "Use it to label reviews that arrive without a fit rating.")

    samples = {
        "(write your own)": "",
        "Example 1": "Gorgeous dress but I could barely zip it up. Very tight in the bust, definitely size up.",
        "Example 2": "Fit like a glove, true to size. Got so many compliments at the wedding!",
        "Example 3": "I was swimming in this dress. Way too loose around the waist and it was long on me.",
    }
    choice = st.selectbox("Start from an example (optional)", list(samples))
    text = st.text_area("Review text", value=samples[choice], height=140,
                        placeholder="e.g., Beautiful color but it ran really tight across the chest...")

    if st.button("Tag this review", type="primary"):
        if len(text.split()) < 3:
            st.warning("Please enter at least a few words so the model has something to read.")
        else:
            X = tfidf.transform([text])
            if X.nnz == 0:
                st.warning("None of these words appear in the model's vocabulary. Try describing how the item fit.")
            else:
                proba = model.predict_proba(X)[0]
                pred = CLASSES[int(np.argmax(proba))]
                label_text = {"small": "Ran small", "fit": "Fit", "large": "Ran large"}[pred]
                st.markdown(f"### Prediction: **{label_text}**")

                prob_df = pd.DataFrame({"fit": CLASSES, "probability": proba})
                st.altair_chart(
                    alt.Chart(prob_df).mark_bar()
                    .encode(y=alt.Y("fit:N", sort=FIT_ORDER, title=None),
                            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]),
                                    axis=alt.Axis(format="%"), title="Model confidence"),
                            color=alt.Color("fit:N", scale=FIT_SCALE, legend=None),
                            tooltip=[alt.Tooltip("probability:Q", format=".1%")])
                    .properties(height=150),
                    width="stretch",
                )

                k = CLASSES.index(pred)
                contrib = X.data * model.coef_[k, X.indices]
                top = pd.DataFrame({"term": VOCAB[X.indices], "contribution": contrib})
                top = top[top["contribution"] > 0].sort_values("contribution", ascending=False).head(8)
                if not top.empty:
                    st.markdown("**Words that pushed toward this label:** " +
                                ", ".join(f"`{t}`" for t in top["term"]))
                if proba.max() < 0.5:
                    st.info("The model is unsure about this review (no label above 50%). A person should check it.")
                st.caption("The model finds about 70% of real fit problems, and about half of the reviews it "
                           "flags as small or large are actually good fits. Use it to prioritize reviews for "
                           "a human check, not as a final answer.")

elif page == "Data & preparation":
    st.title("Data & preparation")
    st.markdown("**Source:** Rent the Runway clothing fit dataset from the McAuley Lab, UC San Diego "
                "(Misra, Wan & McAuley, *Decomposing fit semantics for product size recommendation in "
                "metric spaces*, RecSys 2018). 192,544 reviews with fit feedback, ratings, occasion, "
                "body measurements, and review text.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Raw reviews", "192,544")
    c2.metric("After cleaning", f"{len(df):,}")
    c3.metric("Kept", f"{len(df) / 192_544 * 100:.1f}%")

    st.markdown("### Cleaning decisions")
    log = pd.DataFrame([
        ["Data types", "Weight ('137lbs'), height (5' 8\"), and date stored as text; IDs stored as numbers",
         "Converted weight to lbs, height to inches, date to datetime; IDs to text",
         "Needed for numeric analysis; IDs are labels, not quantities"],
        ["Missing (< 0.5%)", "Age 0.50%, height 0.35%, rating 0.04%, rented for 0.005%",
         "Dropped those rows", "Negligible loss; avoids imputing values for very few records"],
        ["Missing (7–16%)", "Weight 15.6%, bust size 9.6%, body type 7.6%",
         "Flagged, then imputed within each dress size (median for weight, most common value for categories)",
         "Too many to drop; size is complete and closely related to body measurements"],
        ["Duplicates", "Reviews with the same user, item, and date",
         "Dropped, kept the first", "Repeated submissions of one rental experience"],
        ["Invalid values", "Ages under 15 or over 90 (e.g., 0, 117)",
         "Dropped", "Impossible values, likely entry errors"],
        ["Inconsistent categories", "'party: cocktail' (1 review); spelling variants like pant/pants, tee/t-shirt",
         "Merged variants; grouped 68 garment categories into 6 types",
         "Same item written differently; too many tiny groups to compare"],
        ["Text", "Summary and review stored separately; 1,597 reviews under 3 words",
         "Combined into one text field; short reviews kept",
         "Short reviews like 'Perfect fit!' still carry fit information"],
    ], columns=["Check", "What I found", "Decision", "Why"])
    st.dataframe(log, hide_index=True, width="stretch")

    st.markdown("### Values checked and kept")
    st.markdown(
        "- **Height** 54–78 in and **bust size** (bands 28–48, cups aa–j): all realistic.\n"
        "- **Rating** uses a 2–10 scale (even numbers only); shown in this app as 1–5 stars.\n"
        "- **Size** ranges from 0 to 58. Large values form a regular pattern rather than isolated "
        "outliers, suggesting the retailer's own size scale, so they were kept."
    )

    st.markdown("### Reviews over time")
    per_year = df.groupby(df["review_date"].dt.year).size().reset_index(name="reviews")
    per_year.columns = ["year", "reviews"]
    st.altair_chart(
        alt.Chart(per_year).mark_bar(color="#9E9E9E")
        .encode(x=alt.X("year:O", title=None), y=alt.Y("reviews:Q", title="Reviews"),
                tooltip=["year", alt.Tooltip("reviews:Q", format=",")])
        .properties(height=240, title="Most reviews come from the later years of the data"),
        width="stretch",
    )

elif page == "Model":
    st.title("Model")
    st.markdown("""
**Task:** predict whether a review describes an item that ran small, fit, or ran large,
using only the review text.

**Approach:** reviews were converted to TF-IDF features (single words and two-word phrases,
50,000 terms). Data were split 80/20 **by reviewer**, so nobody appears in both training and test
data; otherwise the model could memorize a reviewer's writing style and look better than it is.
Three models were compared: a baseline that always predicts "fit", Complement Naive Bayes,
and logistic regression with balanced class weights.
""")

    st.markdown("### Results on the test set")
    st.dataframe(results_df, hide_index=True, width="stretch")

    plot_df = results_df.melt(id_vars="Model", value_vars=["Accuracy", "Macro-F1"],
                              var_name="Metric", value_name="Score")
    st.altair_chart(
        alt.Chart(plot_df).mark_bar()
        .encode(y=alt.Y("Model:N", title=None), x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Metric:N", scale=alt.Scale(range=["#BDBDBD", FIT_COLORS["small"]])),
                yOffset="Metric:N",
                tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")])
        .properties(height=260,
                    title="The baseline has high accuracy but catches no fit problems; macro-F1 reveals this"),
        width="stretch",
    )

    st.markdown("""
**Why macro-F1:** about 74% of reviews are "fit", so a model that always says "fit" scores 74% accuracy
while never finding a problem. Macro-F1 weighs all three labels equally.

**Chosen model: logistic regression.** It ties Naive Bayes on macro-F1 (about 0.65) but is slightly better
at the labels that matter (small and large), shows which words drive each prediction, and gives
probabilities for the Review tagger.

**How it behaves:** it finds about **70%** of reviews that ran small and **67%** that ran large (recall),
but only about **half** of the reviews it flags are true problems (precision ≈ 0.48). That trade-off is
deliberate: for a merchandiser, missing a fit problem costs more than double-checking a false alarm,
so the tool works best as a screening step.
""")

    if cm_df is not None:
        cm_long = cm_df.reset_index().melt(id_vars=cm_df.index.name or "index",
                                           var_name="Predicted", value_name="share")
        cm_long = cm_long.rename(columns={cm_df.index.name or "index": "True"})
        base = alt.Chart(cm_long).encode(x=alt.X("Predicted:N", sort=FIT_ORDER),
                                         y=alt.Y("True:N", sort=FIT_ORDER))
        st.altair_chart(
            (base.mark_rect().encode(color=alt.Color("share:Q", scale=alt.Scale(scheme="blues"), legend=None))
             + base.mark_text(fontSize=14).encode(
                 text=alt.Text("share:Q", format=".0%"),
                 color=alt.condition("datum.share > 0.5", alt.value("white"), alt.value("black"))))
            .properties(width=320, height=260, title="Confusion matrix (each row sums to 100%)"),
        )

    st.markdown("**Common errors:** reviews that mention size without reporting a poor fit "
                "(e.g., \"others said it ran small, but it fit me\"), and mixed reviews "
                "(e.g., tight in the bust but long overall).")


elif page == "Limitations":
    st.title("Limitations and responsible use")
    st.markdown(f"""
- **Older data.** Reviews were written between {df['review_date'].min():%Y} and
  {df['review_date'].max():%Y}. Sizing, products, and customers may have changed since.
- **One retailer, rental only.** Results describe Rent the Runway rentals and may not apply
  to purchases or other retailers.
- **Mostly women's clothing.** The customer base and products are predominantly women's apparel.
- **Self-reported fit.** Fit labels and body measurements are what customers chose to report.
  Customers who write reviews may differ from those who don't.
- **Imputed body fields.** Missing weight, bust size, and body type (7–16% of reviews) were filled
  using each dress size, which slightly over-represents the most common values.
- **Positive ratings.** About 92% of ratings are 8 or 10 out of 10, so ratings separate good and
  bad experiences only weakly.
- **Moderate model accuracy.** Macro-F1 is about 0.65. About half of the reviews flagged as small
  or large are actually good fits. Use predictions to prioritize reviews for a person to check.
- **Body measurements are personal data.** This tool reports patterns across groups only and
  should not be used to make judgments about individual customers.

**Possible next steps:** add body measurements as model features, compare with a transformer
language model, and test on newer reviews.
""")

