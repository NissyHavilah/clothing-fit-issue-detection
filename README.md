# Clothing Fit Issue Detection

Finding clothing fit problems in customer reviews from the Rent the Runway dataset.

**Live app:** [your Streamlit app link]
**Report:** [Final_Report.pdf](Final_Report.pdf)

## Purpose and intended user

About 1 in 4 rentals in this dataset did not fit. Poor fit lowers ratings and leads customers
to rent a second size as a backup, but the reasons are buried in thousands of free-text reviews.

This project helps **merchandising and product teams at an online clothing retailer** answer:

- Which items run small or large?
- What do customers say is wrong?
- Can fit problems be detected from review text alone, for reviews that arrive without a fit label?

## The app

The Streamlit app has seven pages:

| Page | What it does |
|---|---|
| Home | Purpose, key numbers, how to use the app |
| Explore fit problems | Filter by garment type, occasion, and body type; compare poor-fit rates; see the items that most often run small or large, with their reviews |
| Why it doesn't fit | Words that signal "runs small" vs. "runs large"; search any word to see its fit outcomes |
| Review tagger | Paste a review and get a predicted label (small / fit / large) with the words that drove it |
| Data & preparation | Data source and cleaning decisions |
| Model | Model comparison, metrics, and confusion matrix |
| Limitations | Known limitations and responsible-use notes |

## Data

- **Source:** Rent the Runway clothing fit dataset, McAuley Lab, UC San Diego
  (Misra, Wan & McAuley, "Decomposing fit semantics for product size recommendation in
  metric spaces," RecSys 2018)
- **Size:** 192,544 reviews (2010–2018); 189,069 after cleaning
- **Observation unit:** one customer review of one rental
- **Target:** `fit` (small / fit / large)

The raw file is not stored in this repository because of its size. Download it with:

    python scripts/download_data.py

The cleaned dataset used by the app is included as `data/rtr_app.parquet`.

This is an independent analysis of a public research dataset and is not affiliated with or
endorsed by Rent the Runway.

## Methods

1. **Cleaning:** type conversions; duplicate removal (same user, item, and date); impossible
   ages removed; missing weight, bust size, and body type imputed within each dress size;
   spelling variants of garment categories merged and grouped into six garment types
2. **Exploratory analysis:** fit by garment type, body type, and rating; distinctive words
   for "runs small" vs. "runs large" (smoothed log-odds)
3. **Text representation:** TF-IDF on words and two-word phrases
4. **Models:** baseline (always "fit"), Complement Naive Bayes, logistic regression with
   balanced class weights
5. **Validation:** 80/20 train/test split by reviewer, so no reviewer appears in both sets;
   evaluated with macro-F1, per-class precision and recall, confusion matrix, and error analysis

## Key results

- About 1 in 4 rentals did not fit (13.4% ran small, 12.9% ran large).
- Garment type matters more than body type: poor-fit rates range from 13% (suits) to 32%
  (outerwear) across garment types, but only 25.5–28.5% across body types.
- Rentals that fit average 4.65 stars vs. about 4.2 for poor fits.
- "Runs small" reviews focus on the bust and chest ("zip chest", "couldn't zip");
  "runs large" reviews describe a loose fit overall ("runs huge", "rent smaller").
- Logistic regression reaches a macro-F1 of 0.65, compared with 0.28 for the baseline. It finds
  about 70% of reviews that ran small and 67% that ran large, so it works best as a screening tool.

## Limitations

- Reviews are from 2010–2018, from one rental retailer, mostly women's clothing
- Fit labels and body measurements are self-reported
- About half of the reviews the model flags as small or large are actually good fits
- Imputed body fields slightly over-represent the most common values

## Repository structure

    app.py                  Streamlit app
    requirements.txt        Python dependencies
    Notebooks/
      Cleaning_eda_01.ipynb   Data cleaning and exploratory analysis
      modeling_02.ipynb       Text representation, models, and evaluation
    data/
      rtr_app.parquet         Cleaned dataset used by the app
    models/
      tfidf.joblib            TF-IDF vectorizer
      fit_model.joblib        Logistic regression model
      model_results.csv       Model comparison metrics
      confusion_matrix.csv    Confusion matrix
    scripts/
      download_data.py        Downloads the raw dataset
    Final_Report.pdf        Written report
    AI_DISCLOSURE.md        Generative AI use disclosure

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

Then open http://localhost:8501. Developed with Python 3.11.

## AI use

Generative AI (Claude, by Anthropic) assisted with code, debugging, the app, and documentation.
See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) for details. The written report was written independently.

## References

- Misra, R., Wan, M., & McAuley, J. (2018). Decomposing fit semantics for product size
  recommendation in metric spaces. RecSys '18.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825–2830.
- Streamlit documentation: https://docs.streamlit.io

## Author

Nissy Havilah Muggula, CMSE 830, Fall 2026
    streamlit run app.py

## Status
In development.
