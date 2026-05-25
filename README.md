# Hinglish Sentiment Analysis

A resume-ready NLP project for classifying Hinglish text into **negative**, **positive**, and **neutral** sentiment.

The project focuses on a common evaluation pitfall in synthetic NLP datasets: paraphrase leakage. It builds a grouped Hinglish dataset and uses a group-aware split so variants of the same base sentence never appear in both training and test sets.

## Highlights

- Hinglish sentiment classifier for code-mixed Hindi-English text.
- Group-aware train/test split to reduce memorization.
- TF-IDF + LinearSVC baseline that trains quickly on a normal laptop.
- Evaluation artifacts: metrics JSON, classification report, confusion matrix, score chart, predictions CSV, and serialized model.
- CLI support for both training and prediction.

## Project Structure

```text
.
├── main.py
├── requirements.txt
├── README.md
├── LICENSE
└── outputs/                 # generated after training
    ├── hinglish_sentiment_dataset.csv
    ├── results.csv
    ├── metrics.json
    ├── classification_report.txt
    ├── confusion_matrix.png
    ├── model_scores.png
    └── hinglish_sentiment_model.joblib
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py train
```

Run predictions after training:

```bash
python main.py predict "movie buri nahi thi, genuinely enjoy kiya" "wah kya fast delivery hai, parcel 18 din baad aaya"
```

## Methodology

The dataset contains positive, negative, and neutral Hinglish sentences across patterns such as:

- sarcasm
- negation and double negation
- implicit sentiment
- product/service complaints
- factual neutral statements
- balanced mixed statements

Each seed sentence receives a `group_id`. Generated paraphrases keep the same group, and `GroupShuffleSplit` ensures no group is shared between train and test. This makes the evaluation more honest than a random row-level split.

## Model

The current model is a classical NLP baseline:

- text normalization with negation preservation
- word n-gram TF-IDF features
- balanced LinearSVC classifier

This choice keeps the project lightweight and reproducible while still demonstrating a strong ML workflow.

## Outputs

After training, open the `outputs/` folder to inspect:

- `metrics.json`: accuracy, precision, recall, and weighted F1
- `classification_report.txt`: per-class precision/recall/F1
- `confusion_matrix.png`: class-level error visualization
- `model_scores.png`: summary chart
- `hinglish_sentiment_model.joblib`: saved inference pipeline

## Resume Talking Points

- Built an end-to-end NLP pipeline for Hinglish sentiment classification.
- Designed a leakage-resistant synthetic benchmark using group-aware splitting.
- Implemented reproducible training, evaluation, artifact generation, and command-line inference.
- Preserved sentiment-critical negation tokens during preprocessing.

## License

MIT License.
