# Clothing Fit Issue Detection
**Live app:** [your Streamlit app link]
**Final report:** [Final_Report.pdf](Final_Report.pdf)

A Streamlit app that helps merchandising teams at an online clothing retailer find which items
run small or large, see what customers say is wrong, and tag fit problems in new reviews,
using customer reviews from the Rent the Runway dataset.

## Project purpose
When a rented dress doesn't fit, customers give lower ratings, and some even rent a second size
as a backup. About 1 in 4 rentals in this dataset did not fit. The reasons are written in
customer reviews, but there are far too many reviews for a team to read one by one. This app
analyzes 189,069 reviews to show where fit problems happen, how customers describe them, and
which specific items need attention. It also includes a text model that can tag new reviews
that arrive without a fit label, such as emails or reviews from other websites.

**Who it's for:** merchandising and product teams at an online clothing retailer, who decide
on size charts, "size up / size down" notes, and which items to fix.

## Primary question
Which items run small or large, and what do customers say is wrong with the fit?

**Supporting questions:**
- **Where:** Which garment types, occasions, and body types have the most fit problems, and do
  they tend to run small or large?
- **Why:** What words do customers use when an item runs small vs. large?
- **Detection:** Can fit problems be detected from the review text alone?

## What the app does
The app has seven pages:
- **Home:** what the app is for, how to use it, and the key numbers.
- **Explore fit problems:** filter by garment type, occasion, and body type; compare poor-fit
  rates across groups; see the items that most often run small or large and read their reviews.
- **Why it doesn't fit:** the words that signal "runs small" vs. "runs large", and a search box
  to see how often reviews mentioning any word (e.g., "bust") report each fit outcome.
- **Review tagger:** paste a review and get a predicted label (ran small, fit, or ran large),
  the model's confidence, and the words that drove the prediction.
- **Data & preparation:** the data source and the key cleaning decisions.
- **Model:** model comparison, evaluation metrics, and the confusion matrix.
- **Limitations:** what the data and the model can and can't tell you.

## Data
**Source:** Rent the Runway clothing fit dataset, McAuley Lab, UC San Diego
([dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets.html)).
Misra, Wan & McAuley, "Decomposing fit semantics for product size recommendation in metric
spaces," RecSys 2018.

**Period:** reviews written between November 2010 and January 2018.

**Observation unit:** one row is one customer review of one rental. It has the review text and
summary, the fit label (small, fit, or large), the garment category, the occasion it was rented
for, the customer's body type and measurements (weight, height, age, bust size), the size rented,
the rating, and the review date. Five fields were created during cleaning: three missing-value
flags (weight, bust size, body type), a garment-type group (6 groups + Other), and a combined
text field (summary + review) used by the model.

**Final app data:** 192,544 raw reviews × 15 columns, cleaned to 189,069 reviews × 20 columns.

This is an independent analysis of a public research dataset and is not affiliated with or
endorsed by Rent the Runway.

## Data access
To run the app, you don't need to download anything. The cleaned data
(`data/rtr_app.parquet`, about 20 MB) and the trained model (`models/`) are in the repo,
so the app runs straight after cloning. No API key or login is needed.

To rebuild the data and model from scratch:
1. Download the raw data (about 31 MB) from the project folder:

       python scripts/download_data.py

   This saves `data/renttherunway_final_data.json.gz`. You can also download it manually from
   the dataset page above.
2. Open the notebooks from the `Notebooks/` folder and run `Cleaning_eda_01.ipynb`, then
   `modeling_02.ipynb`. They use relative paths (`../data/`, `../models/`), so no folder
   settings need to change.

The raw file and the full cleaned file (`rtr_clean.parquet`) are too large for GitHub, so they
aren't included. Notebook 1 recreates the cleaned files.

## Repository contents
| File | What it does |
|---|---|
| `app.py` | Streamlit app |
| `Notebooks/Cleaning_eda_01.ipynb` | Loads the raw data, assesses and cleans it, and explores fit problems |
| `Notebooks/modeling_02.ipynb` | Builds TF-IDF features, trains and evaluates three models, saves the final model |
| `data/rtr_app.parquet` | Cleaned data used by the app |
| `models/tfidf.joblib`, `models/fit_model.joblib` | Trained TF-IDF vectorizer and logistic regression model |
| `models/model_results.csv`, `models/confusion_matrix.csv` | Model evaluation results shown in the app |
| `scripts/download_data.py` | Downloads the raw dataset |
| `requirements.txt` | Python dependencies |
| `Final_Report.pdf` | Final written report |
| `AI_DISCLOSURE.md` | AI-use disclosure |

## Setup and run
Requires Python 3.10+ (deployed with Python 3.11).

    # 1. Clone the repository
    git clone https://github.com/NissyHavilah/clothing-fit-issue-detection.git
    cd clothing-fit-issue-detection

    # 2. (Optional) Create and activate a virtual environment
    python -m venv .venv
    .venv\Scripts\activate           # Mac/Linux: source .venv/bin/activate

    # 3. Install dependencies
    pip install -r requirements.txt

    # 4. Run the app
    streamlit run app.py

The app opens at http://localhost:8501. No data download is needed, because the cleaned data
and the trained model are already in the repo.

To reproduce the analysis, download the raw data (see Data access), then run notebook 1 and
then notebook 2. The notebooks also need `matplotlib` and `seaborn` (`pip install matplotlib seaborn`).

## Methods and key results
- **Cleaning:** fixed data types, removed duplicate submissions and impossible ages, imputed
  missing weight, bust size, and body type within each dress size, and merged spelling variants
  of garment categories.
- **Fit problems are common:** about 1 in 4 rentals did not fit (13.4% ran small, 12.9% ran large),
  and poor fits receive lower ratings (4.65 vs. about 4.2 stars).
- **Garment type matters more than body type:** poor-fit rates range from 13% (suits) to 32%
  (outerwear) across garment types, but only from 25.5% to 28.5% across body types.
- **Customers describe the two problems differently:** "runs small" reviews focus on the bust
  and chest ("zip chest", "couldn't zip"), while "runs large" reviews describe a loose fit overall
  ("runs huge", "rent smaller").
- **Model:** reviews were converted to TF-IDF features and split 80/20 by reviewer. Logistic
  regression with balanced class weights reached a macro-F1 of 0.65, compared with 0.28 for a
  baseline that always predicts "fit". It finds about 70% of reviews that ran small and 67% that
  ran large.

## Key limitations
- **Older data.** Reviews are from 2010–2018; sizing and products may have changed since.
- **One retailer, rentals only.** Results describe Rent the Runway rentals of mostly women's
  clothing and may not apply to purchases or other retailers.
- **Self-reported fit.** Fit labels and body measurements are what customers chose to report.
- **Imputed body fields.** Filling missing values by dress size slightly over-represents the most
  common values.
- **Moderate model accuracy.** About half of the reviews the model flags as small or large are
  actually good fits, so it works best as a screening tool for a person to check, not a final answer.
- **Staff reviews.** About 1% of reviews appear to be written by retailer staff ("Stylist Review")
  rather than customers.

## AI use
Generative AI (Claude, by Anthropic) was used for coding support, debugging, app development,
and documentation. See [AI_DISCLOSURE.md](AI_DISCLOSURE.md). The written report was written
independently.

## References
- Misra, R., Wan, M., & McAuley, J. (2018). Decomposing fit semantics for product size
  recommendation in metric spaces. Proceedings of the 12th ACM Conference on Recommender
  Systems (RecSys '18), 422–426.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine
  Learning Research, 12, 2825–2830.
- McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of the
  9th Python in Science Conference, 56–61.
- VanderPlas, J., et al. (2018). Altair: Interactive statistical visualizations for Python.
  Journal of Open Source Software, 3(32), 1057.
- Streamlit documentation: https://docs.streamlit.io

## Author
Nissy Havilah Muggula, CMSE 830, Fall 2026
