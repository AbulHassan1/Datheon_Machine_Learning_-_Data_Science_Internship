"""
NLP Sentiment Classification on Customer Reviews (TF-IDF)
---------------------------------------------------------
Pipeline:
  1. Load reviews (review_text, sentiment) with Pandas
  2. Preprocess: lowercase, strip HTML tags and punctuation, tokenize,
     remove stopwords (KEEPING negations like "not"/"no"), lemmatize (NLTK)
  3. TF-IDF features: TfidfVectorizer(max_features=5000)
  4. Train and compare MultinomialNB and LogisticRegression
  5. predict_sentiment() for live custom phrases (interactive prompt)

Evaluation adapts to dataset size:
  - 40+ reviews  -> stratified 80/20 train/test split
  - fewer        -> leave-one-out cross-validation (an 80/20 split of a tiny
                    dataset would leave only a couple of test rows)

Usage:
    python sentiment_classifier.py                  # train, evaluate, then chat
    python sentiment_classifier.py reviews.csv      # custom dataset
    python sentiment_classifier.py --no-interactive # skip the live prompt
    python sentiment_classifier.py --movie-reviews  # use NLTK's 2,000 labelled
                                                    # movie reviews (larger corpus)

Requires: pandas scikit-learn nltk matplotlib seaborn
Outputs are saved in the 'outputs/' folder next to this script.
"""

import os
import re
import sys

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
TEXT_COL, LABEL_COL = "review_text", "sentiment"
LABELS = ["negative", "positive"]
SPLIT_MIN_ROWS = 40  # below this, use leave-one-out instead of 80/20

# Negations flip sentiment ("not worth the money"), so never drop them
NEGATIONS = {"no", "not", "nor", "never", "n't", "cannot", "without"}

# ------------------------------ NLTK setup ------------------------------- #
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)
    STOPWORDS = set(stopwords.words("english"))
    LEMMATIZER = WordNetLemmatizer()
    LEMMATIZER.lemmatize("test")  # fails fast if the corpus is unavailable
except Exception:  # offline or NLTK missing -> regex-only fallback
    print("Note: NLTK data unavailable; using built-in stopwords, no lemmatization.")
    STOPWORDS = {"a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
                 "i", "me", "my", "we", "our", "you", "your", "it", "its", "this",
                 "that", "these", "those", "and", "or", "but", "if", "of", "to",
                 "in", "on", "at", "for", "with", "as", "by", "from", "so", "than",
                 "too", "very", "do", "does", "did", "have", "has", "had"}
    LEMMATIZER = None

STOPWORDS -= NEGATIONS


# ----------------------------- preprocessing ----------------------------- #
def clean_text(text: str) -> str:
    """Lowercase, remove HTML/punctuation, drop stopwords, lemmatize."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)          # HTML tags
    text = re.sub(r"[^a-z\s]", " ", text)         # punctuation, digits
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    if LEMMATIZER:
        tokens = [LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(t, "v"), "n")
                  for t in tokens]
    return " ".join(tokens)


def load_movie_reviews() -> pd.DataFrame:
    """NLTK's movie_reviews corpus: 2,000 reviews labelled pos/neg."""
    try:
        nltk.download("movie_reviews", quiet=True)
        from nltk.corpus import movie_reviews
        rows = [(movie_reviews.raw(f), "positive" if c == "pos" else "negative")
                for c in movie_reviews.categories()
                for f in movie_reviews.fileids(c)]
    except Exception as exc:
        sys.exit(f"Error: could not load NLTK movie_reviews corpus ({exc}).")
    return pd.DataFrame(rows, columns=[TEXT_COL, LABEL_COL])


def load_data(path: str, use_movie_reviews: bool = False) -> pd.DataFrame:
    if use_movie_reviews:
        df = load_movie_reviews()
        path = "NLTK movie_reviews corpus"
    else:
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            sys.exit(f"Error: dataset '{path}' not found.")
    missing = {TEXT_COL, LABEL_COL} - set(df.columns)
    if missing:
        sys.exit(f"Error: dataset must contain columns {sorted(missing)}.")

    print(f"Loaded {path}: {len(df)} reviews")
    print("Label counts:", df[LABEL_COL].value_counts().to_dict())

    df = df.dropna(subset=[TEXT_COL, LABEL_COL])
    df[LABEL_COL] = df[LABEL_COL].str.lower().str.strip()
    other = df[~df[LABEL_COL].isin(LABELS)]
    if len(other):
        print(f"Excluding {len(other)} review(s) labelled "
              f"{sorted(other[LABEL_COL].unique())} (binary task: positive vs negative)")
    df = df[df[LABEL_COL].isin(LABELS)].copy()
    df["clean_text"] = df[TEXT_COL].apply(clean_text)
    print(f"Using {len(df)} reviews for training/evaluation\n")
    return df


# ------------------------------- modeling -------------------------------- #
def make_pipeline(classifier) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", classifier),
    ])


def get_models() -> dict:
    return {
        "Multinomial Naive Bayes": make_pipeline(MultinomialNB()),
        "Logistic Regression": make_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    }


def evaluate(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    X, y = df["clean_text"], df[LABEL_COL]
    use_split = len(df) >= SPLIT_MIN_ROWS and y.value_counts().min() >= 2
    if use_split:
        print("Evaluation: stratified 80/20 train/test split\n")
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    else:
        print(f"Evaluation: leave-one-out cross-validation "
              f"(only {len(df)} reviews, an 80/20 split would test on ~{max(1, round(len(df)*0.2))})\n")

    rows, fig_data = [], {}
    for name, model in models.items():
        if use_split:
            model.fit(X_tr, y_tr)
            y_true, y_pred = y_te, model.predict(X_te)
        else:
            y_true = y
            y_pred = cross_val_predict(model, X, y, cv=LeaveOneOut())
        acc = accuracy_score(y_true, y_pred)
        rows.append({"Model": name, "Accuracy": round(acc, 4), "Evaluated on": len(y_true)})
        fig_data[name] = confusion_matrix(y_true, y_pred, labels=LABELS)
        print("=" * 55)
        print(f"{name}  (accuracy {acc:.3f} on {len(y_true)} reviews)")
        print("=" * 55)
        print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0))

    plot_confusion(fig_data)
    # Final models use ALL labelled data for live predictions
    for model in models.values():
        model.fit(X, y)
    return pd.DataFrame(rows)


def plot_confusion(cms: dict) -> None:
    fig, axes = plt.subplots(1, len(cms), figsize=(6 * len(cms), 4.5))
    for ax, (name, cm) in zip(axes, cms.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=LABELS, yticklabels=LABELS, ax=ax)
        ax.set_title(f"{name}\nConfusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close(fig)


def top_words(model: Pipeline, n: int = 8) -> None:
    """Show the words each class relies on most (Logistic Regression)."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    words = vec.get_feature_names_out()
    order = clf.coef_[0].argsort()
    print("Most negative words:", ", ".join(words[order[:n]]))
    print("Most positive words:", ", ".join(words[order[-n:][::-1]]), "\n")


# ------------------------------ live inference --------------------------- #
def predict_sentiment(text: str, model: Pipeline) -> dict:
    """Return the predicted label and class probabilities for a raw phrase."""
    cleaned = clean_text(text)
    if not cleaned.strip():
        return {"label": "unknown", "confidence": 0.0, "cleaned": cleaned}
    proba = model.predict_proba([cleaned])[0]
    classes = model.named_steps["clf"].classes_
    best = proba.argmax()
    return {"label": classes[best], "confidence": float(proba[best]), "cleaned": cleaned}


def interactive_loop(models: dict) -> None:
    nb = models["Multinomial Naive Bayes"]
    lr = models["Logistic Regression"]
    print("Type a review to classify it (or 'quit' to exit).")
    print("Tip: the model only knows words from its training data.\n")
    while True:
        try:
            text = input("Review> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit", "q", "bye"}:
            break
        if not text:
            continue
        a, b = predict_sentiment(text, nb), predict_sentiment(text, lr)
        print(f"  Naive Bayes        : {a['label']:<9} ({a['confidence']:.0%})")
        print(f"  Logistic Regression: {b['label']:<9} ({b['confidence']:.0%})")
        if min(a["confidence"], b["confidence"]) < 0.6:
            print("  (low confidence: few known words in this phrase)")
        print()


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_path = args[0] if args else os.path.join(BASE_DIR, "sentiment_reviews.csv")

    df = load_data(data_path, use_movie_reviews="--movie-reviews" in sys.argv)
    if df[LABEL_COL].nunique() < 2:
        sys.exit("Error: need both positive and negative reviews to train.")

    models = get_models()
    results = evaluate(models, df)
    results.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)
    print("BENCHMARK SUMMARY")
    print(results.to_string(index=False), "\n")
    top_words(models["Logistic Regression"])

    if "--no-interactive" not in sys.argv:
        interactive_loop(models)


if __name__ == "__main__":
    main()
