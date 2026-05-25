"""Hinglish sentiment analysis training and inference.

This project builds a compact, reproducible Hinglish sentiment dataset,
uses a group-aware split to avoid paraphrase leakage, trains a TF-IDF +
LinearSVC baseline, and writes resume-friendly outputs under ``outputs/``.

Usage:
    python main.py train
    python main.py predict "movie buri nahi thi, genuinely enjoy kiya"
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


RANDOM_SEED = 42
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "hinglish_sentiment_model.joblib"
DATASET_PATH = OUTPUT_DIR / "hinglish_sentiment_dataset.csv"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
RESULTS_PATH = OUTPUT_DIR / "results.csv"
REPORT_PATH = OUTPUT_DIR / "classification_report.txt"
CONFUSION_PATH = OUTPUT_DIR / "confusion_matrix.png"
BAR_CHART_PATH = OUTPUT_DIR / "model_scores.png"

LABELS = {
    0: "negative",
    1: "positive",
    2: "neutral",
}


@dataclass(frozen=True)
class SeedSentence:
    text: str
    label: int
    pattern: str


SEED_SENTENCES: list[SeedSentence] = [
    # Positive: negation, relief, implied success, and contrast.
    SeedSentence("movie buri nahi thi, genuinely enjoy kiya", 1, "negation_positive"),
    SeedSentence("khaana utna kharaab nahi tha, taste kaafi acha nikla", 1, "negation_positive"),
    SeedSentence("service slow thi lekin staff ne issue respectfully solve kar diya", 1, "contrast_positive"),
    SeedSentence("exam tough laga par result expected se better aa gaya", 1, "contrast_positive"),
    SeedSentence("doctor ne report dekhi aur bola sab normal hai", 1, "implicit_positive"),
    SeedSentence("offer letter inbox mein aaya, joining bonus bhi confirm hai", 1, "implicit_positive"),
    SeedSentence("train aaj delay nahi hui, office time pe pahunch gaya", 1, "relief_positive"),
    SeedSentence("presentation ke baad manager ne publicly appreciate kiya", 1, "work_positive"),
    SeedSentence("phone reviews se better nikla, battery bhi decent hai", 1, "product_positive"),
    SeedSentence("trip ka pehla din rough tha lekin baaki din zabardast rahe", 1, "contrast_positive"),
    SeedSentence("salary hike chhoti thi par job secure hai aur team achi hai", 1, "mixed_positive"),
    SeedSentence("client ne bola exactly yahi output chahiye tha", 1, "implicit_positive"),
    SeedSentence("maa ki surgery successful rahi, doctor ne thumbs up diya", 1, "relief_positive"),
    SeedSentence("interview utna tough nahi nikla, confidence wapas aa gaya", 1, "negation_positive"),
    SeedSentence("naya ghar chhota hai lekin location perfect hai", 1, "mixed_positive"),
    SeedSentence("app crash nahi hua demo ke time, huge relief", 1, "relief_positive"),
    SeedSentence("ye nahi keh sakta ki maza nahi aaya, actually bahut maza aaya", 1, "double_negation"),
    SeedSentence("result disappointing nahi tha, marks expected se better aaye", 1, "negation_positive"),
    SeedSentence("boss strict nahi tha aaj, meeting productive rahi", 1, "work_positive"),
    SeedSentence("freelance client ne is baar payment time pe kar di", 1, "work_positive"),
    # Negative: sarcasm, implicit failure, near-identical traps, and complaint.
    SeedSentence("wah kya fast delivery hai, parcel 18 din baad aaya", 0, "sarcasm_negative"),
    SeedSentence("superb service, bank ne 2 ghante queue mein khada rakha", 0, "sarcasm_negative"),
    SeedSentence("doctor ne scan dekha, nurse ko bahar bulaya aur door band kar diya", 0, "implicit_negative"),
    SeedSentence("HR ne callback diya, bola is baar aage badhna possible nahi", 0, "implicit_negative"),
    SeedSentence("salary nahi aayi aur EMI bounce ho gayi", 0, "financial_negative"),
    SeedSentence("app update ke baad data lost ho gaya", 0, "product_negative"),
    SeedSentence("train pe chadha, announcement hua seedha hospital route hai", 0, "near_identical_negative"),
    SeedSentence("kya honest politician hai, 15 saal mein 6 bungalow bana liye", 0, "sarcasm_negative"),
    SeedSentence("customer care ne 40 minute hold pe rakha phir call cut kar di", 0, "service_negative"),
    SeedSentence("exam easy tha par andar se bilkul satisfaction nahi hai", 0, "contrast_negative"),
    SeedSentence("office badge swipe kiya, access revoked message aaya", 0, "implicit_negative"),
    SeedSentence("5 saal ki relationship text message pe khatam ho gayi", 0, "personal_negative"),
    SeedSentence("team 8 matches se haar rahi hai, coach tactical genius hai", 0, "sarcasm_negative"),
    SeedSentence("order tracking 19 days se in transit hi dikha raha hai", 0, "service_negative"),
    SeedSentence("phone warranty kal khatam hui aur aaj screen crack ho gayi", 0, "product_negative"),
    SeedSentence("client ne fifth revision bhej diya without clear comments", 0, "work_negative"),
    SeedSentence("building notice mein 30 day eviction likha tha", 0, "implicit_negative"),
    SeedSentence("doctor ne report dekhi aur bola hum try karenge", 0, "near_identical_negative"),
    SeedSentence("manager bolta family ho, phir weekend pe unpaid work de deta hai", 0, "work_negative"),
    SeedSentence("electricity bill mein surprise charge aa gaya without explanation", 0, "financial_negative"),
    # Neutral: factual, mixed, conditional, and ambiguous.
    SeedSentence("India ne match jeeta, final score 289 for 6 tha", 2, "factual_neutral"),
    SeedSentence("RBI ne repo rate 6.5 percent pe unchanged rakha", 2, "factual_neutral"),
    SeedSentence("company ne Q3 revenue 38821 crore report kiya", 2, "factual_neutral"),
    SeedSentence("traffic rule update mein red zone parking fine badha diya gaya", 2, "factual_neutral"),
    SeedSentence("phone ka processor fast hai lekin battery average hai", 2, "balanced_neutral"),
    SeedSentence("restaurant ka decor acha tha lekin food average tha", 2, "balanced_neutral"),
    SeedSentence("project mein kuch seekha bhi aur kaafi time bhi gaya", 2, "ambiguous_neutral"),
    SeedSentence("agar surgery successful rahi toh discharge 5 din mein hoga", 2, "conditional_neutral"),
    SeedSentence("result dekh ke aage ka plan banana padega", 2, "ambiguous_neutral"),
    SeedSentence("meeting kal 11 baje conference room B mein hai", 2, "factual_neutral"),
    SeedSentence("appraisal letter mein rating meets expectations thi", 2, "factual_neutral"),
    SeedSentence("court order ke hisaab se property 50 50 divide hogi", 2, "factual_neutral"),
    SeedSentence("weather department ne weekend rain alert issue kiya", 2, "factual_neutral"),
    SeedSentence("agar RBI rate cut kare toh EMI kam ho sakti hai", 2, "conditional_neutral"),
    SeedSentence("unka decision sahi tha ya galat perspective pe depend karta hai", 2, "ambiguous_neutral"),
    SeedSentence("college notice board pe semester schedule publish hua", 2, "factual_neutral"),
    SeedSentence("stock market opening mein 500 points down tha", 2, "factual_neutral"),
    SeedSentence("new laptop lightweight hai par ports kam hain", 2, "balanced_neutral"),
    SeedSentence("shayad ho, shayad na ho, abhi kuch pakka nahi", 2, "ambiguous_neutral"),
    SeedSentence("flight gate change ho ke terminal 2 announce hua", 2, "factual_neutral"),
]


PREFIXES = [
    "",
    "honestly, ",
    "yaar, ",
    "mere hisaab se ",
    "aaj kal ",
    "not gonna lie, ",
]

SUFFIXES = [
    "",
    " overall",
    " bas itna hi",
    " mere liye",
    " sach mein",
    " no drama",
]

REPLACEMENTS = [
    ("acha", "accha"),
    ("kaafi", "quite"),
    ("lekin", "par"),
    ("issue", "problem"),
    ("time pe", "samay par"),
    ("bahut", "bohot"),
    ("movie", "film"),
    ("phone", "mobile"),
    ("client", "customer"),
    ("manager", "lead"),
    ("result", "score"),
]

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "this", "to",
    "was", "were", "will", "with", "ka", "ki", "ke", "ko", "se", "aur", "tha",
    "thi", "hain", "hai", "ho", "ye", "yeh", "vo", "woh", "ek", "ab", "jo",
    "mein", "par", "pe", "kuch", "sab", "iss", "us", "jab", "tab", "toh",
    "ne", "ya", "mere", "liye",
}

NEGATION_WORDS = {"nahi", "nahin", "na", "mat", "no", "not", "never", "nhi", "nai"}


def clean_text(text: str) -> str:
    """Normalize text while preserving negation terms."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [
        token
        for token in text.split()
        if len(token) > 1 and (token not in STOP_WORDS or token in NEGATION_WORDS)
    ]
    return " ".join(tokens)


def make_variant(text: str, rng: random.Random, idx: int) -> str:
    """Create lightweight paraphrases without changing the sentiment label."""
    variant = text
    for source, target in rng.sample(REPLACEMENTS, k=3):
        if source in variant and rng.random() < 0.65:
            variant = variant.replace(source, target)
    prefix = PREFIXES[idx % len(PREFIXES)]
    suffix = SUFFIXES[(idx // len(PREFIXES)) % len(SUFFIXES)]
    return f"{prefix}{variant}{suffix}".strip()


def build_dataset(variants_per_seed: int = 8) -> pd.DataFrame:
    """Build a grouped synthetic benchmark dataset for Hinglish sentiment."""
    rng = random.Random(RANDOM_SEED)
    rows: list[dict[str, object]] = []

    for group_id, seed in enumerate(SEED_SENTENCES, start=1):
        seen = set()
        candidates = [seed.text]
        for idx in range(variants_per_seed):
            candidates.append(make_variant(seed.text, rng, idx))

        for text in candidates:
            normalized = text.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            rows.append(
                {
                    "text": text,
                    "clean_text": clean_text(text),
                    "label": seed.label,
                    "sentiment": LABELS[seed.label],
                    "pattern": seed.pattern,
                    "group_id": group_id,
                }
            )

    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def split_dataset(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by group_id so variants of one seed never leak across sets."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(df["clean_text"], df["label"], groups=df["group_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    train_groups = set(train_df["group_id"])
    test_groups = set(test_df["group_id"])
    overlap = train_groups.intersection(test_groups)
    if overlap:
        raise RuntimeError(f"Group leakage detected: {sorted(overlap)[:5]}")
    return train_df, test_df


def build_pipeline() -> Pipeline:
    """Create a strong classical NLP baseline that trains quickly."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 3),
                    max_features=25000,
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LinearSVC(
                    C=0.6,
                    class_weight="balanced",
                    max_iter=6000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def compute_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, float]:
    y_true = list(y_true)
    y_pred = list(y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def save_confusion_matrix(y_true: Iterable[int], y_pred: Iterable[int]) -> None:
    matrix = confusion_matrix(list(y_true), list(y_pred), labels=[0, 1, 2])
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[LABELS[i] for i in [0, 1, 2]],
        yticklabels=[LABELS[i] for i in [0, 1, 2]],
    )
    plt.title("Hinglish Sentiment Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(CONFUSION_PATH, dpi=160)
    plt.close()


def save_score_chart(metrics: dict[str, float]) -> None:
    score_df = pd.DataFrame(
        {
            "metric": ["Accuracy", "Precision", "Recall", "F1"],
            "score": [
                metrics["accuracy"],
                metrics["precision_weighted"],
                metrics["recall_weighted"],
                metrics["f1_weighted"],
            ],
        }
    )
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=score_df, x="metric", y="score", palette="viridis", hue="metric", legend=False)
    ax.set_ylim(0, 1)
    ax.set_title("TF-IDF + LinearSVC Evaluation")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3)
    plt.tight_layout()
    plt.savefig(BAR_CHART_PATH, dpi=160)
    plt.close()


def train() -> dict[str, float]:
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = build_dataset()
    train_df, test_df = split_dataset(df)
    model = build_pipeline()
    model.fit(train_df["clean_text"], train_df["label"])

    predictions = model.predict(test_df["clean_text"])
    metrics = compute_metrics(test_df["label"], predictions)
    report = classification_report(
        test_df["label"],
        predictions,
        labels=[0, 1, 2],
        target_names=[LABELS[i] for i in [0, 1, 2]],
        zero_division=0,
    )

    results_df = test_df[["text", "sentiment", "pattern"]].copy()
    results_df["prediction"] = [LABELS[int(label)] for label in predictions]
    results_df["correct"] = results_df["sentiment"] == results_df["prediction"]

    df.to_csv(DATASET_PATH, index=False)
    results_df.to_csv(RESULTS_PATH, index=False)
    REPORT_PATH.write_text(report, encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(model, MODEL_PATH)
    save_confusion_matrix(test_df["label"], predictions)
    save_score_chart(metrics)

    print("\nTraining complete")
    print(f"Dataset rows: {len(df)}")
    print(f"Train rows:   {len(train_df)}")
    print(f"Test rows:    {len(test_df)}")
    print(f"Weighted F1:  {metrics['f1_weighted']:.3f}")
    print(f"Accuracy:     {metrics['accuracy']:.3f}")
    print(f"\nArtifacts saved in: {OUTPUT_DIR}")
    print(f"- {DATASET_PATH.name}")
    print(f"- {RESULTS_PATH.name}")
    print(f"- {REPORT_PATH.name}")
    print(f"- {CONFUSION_PATH.name}")
    print(f"- {BAR_CHART_PATH.name}")
    print(f"- {MODEL_PATH.name}")

    return metrics


def load_model() -> Pipeline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python main.py train` first."
        )
    return joblib.load(MODEL_PATH)


def predict(texts: list[str]) -> None:
    model = load_model()
    cleaned = [clean_text(text) for text in texts]
    predictions = model.predict(cleaned)

    print("\nPredictions")
    for original, label in zip(texts, predictions):
        print(f"- {LABELS[int(label)]:<8} | {original}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and use a Hinglish sentiment classifier.")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("train", help="Build the dataset, train the model, and save artifacts.")

    predict_parser = subparsers.add_parser("predict", help="Predict sentiment for one or more texts.")
    predict_parser.add_argument("texts", nargs="+", help="Text snippets to classify.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command in (None, "train"):
        train()
    elif args.command == "predict":
        predict(args.texts)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
