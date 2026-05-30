from __future__ import annotations

import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_CSV_PATH = PROJECT_DIR / "Phishing_Email.csv"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"
MODEL_PATH = MODEL_DIR / "phishing_email_model.joblib"
CONFUSION_MATRIX_PATH = REPORT_DIR / "confusion_matrix.png"


TEXT_COLUMN_CANDIDATES = (
    "text",
    "email",
    "email_text",
    "body",
    "message",
    "content",
    "subject",
)
LABEL_COLUMN_CANDIDATES = (
    "label",
    "class",
    "category",
    "type",
    "status",
    "prediction",
)
PHISHING_WORDS = (
    "urgent",
    "verify",
    "password",
    "account",
    "login",
    "click",
    "confirm",
    "bank",
    "suspended",
    "security",
    "limited",
    "winner",
    "prize",
)


def pick_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {column.lower().strip().replace(" ", "_"): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def load_email_data(csv_path: Path) -> tuple[pd.DataFrame, str, str]:
    df = pd.read_csv(csv_path)
    df.columns = [str(column).strip() for column in df.columns]

    text_column = pick_column(df.columns.tolist(), TEXT_COLUMN_CANDIDATES)
    label_column = pick_column(df.columns.tolist(), LABEL_COLUMN_CANDIDATES)

    if text_column is None:
        text_column = df.select_dtypes(include="object").columns[0]

    if label_column is None:
        possible_labels = [
            column
            for column in df.columns
            if column != text_column and 1 < df[column].nunique(dropna=True) <= 5
        ]
        if not possible_labels:
            raise ValueError(
                "Could not detect the label column. Please rename it to 'label' or 'class'."
            )
        label_column = possible_labels[0]

    df = df[[text_column, label_column]].dropna()
    df[text_column] = df[text_column].astype(str)
    df[label_column] = df[label_column].map(normalize_label)
    df = df.dropna()

    if df[label_column].nunique() != 2:
        raise ValueError("The label column must contain exactly two classes after cleaning.")

    return df, text_column, label_column


def normalize_label(value: object) -> str | None:
    label = str(value).strip().lower()
    if label in {"1", "phishing", "phish", "spam", "malicious", "bad"}:
        return "Phishing"
    if label in {"0", "safe", "legitimate", "ham", "benign", "good"}:
        return "Safe"
    if "phish" in label or "spam" in label:
        return "Phishing"
    if "safe" in label or "legit" in label or "ham" in label:
        return "Safe"
    return None


def extract_url_and_keyword_features(texts: pd.Series | pd.DataFrame) -> pd.DataFrame:
    if isinstance(texts, pd.DataFrame):
        text_series = texts.iloc[:, 0]
    else:
        text_series = texts

    rows = []
    for raw_text in text_series.fillna("").astype(str):
        lowered = raw_text.lower()
        urls = re.findall(r"https?://\S+|www\.\S+", lowered)
        rows.append(
            {
                "url_count": len(urls),
                "has_url": int(bool(urls)),
                "contains_ip_url": int(bool(re.search(r"https?://\d{1,3}(?:\.\d{1,3}){3}", lowered))),
                "exclamation_count": lowered.count("!"),
                "keyword_count": sum(word in lowered for word in PHISHING_WORDS),
                "text_length": len(lowered),
            }
        )
    return pd.DataFrame(rows)


def build_model(text_column: str) -> Pipeline:
    features = ColumnTransformer(
        transformers=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=20000,
                ),
                text_column,
            ),
            (
                "manual",
                Pipeline(
                    steps=[
                        ("features", FunctionTransformer(extract_url_and_keyword_features)),
                        ("scale", StandardScaler()),
                    ]
                ),
                [text_column],
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("features", features),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def save_confusion_matrix(y_test: pd.Series, predictions: pd.Series | list[str]) -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    labels = ["Safe", "Phishing"]
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Phishing Email Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()


def train() -> Pipeline:
    if not LOCAL_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {LOCAL_CSV_PATH}. Place Phishing_Email.csv in the project folder."
        )

    csv_path = LOCAL_CSV_PATH
    df, text_column, label_column = load_email_data(csv_path)

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df[label_column],
    )

    model = build_model(text_column)
    model.fit(train_df[[text_column]], train_df[label_column])
    predictions = model.predict(test_df[[text_column]])

    print(f"Dataset file: {csv_path}")
    print(f"Text column: {text_column}")
    print(f"Label column: {label_column}")
    print(f"Accuracy: {accuracy_score(test_df[label_column], predictions):.4f}")
    print("\nClassification Report:")
    print(classification_report(test_df[label_column], predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(test_df[label_column], predictions, labels=["Safe", "Phishing"]))

    save_confusion_matrix(test_df[label_column], predictions)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "text_column": text_column}, MODEL_PATH)

    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved confusion matrix: {CONFUSION_MATRIX_PATH}")
    return model


def predict_email(email_text: str) -> tuple[str, float]:
    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    text_column = saved["text_column"]
    sample = pd.DataFrame([{text_column: email_text}])
    prediction = str(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]
    class_index = list(model.classes_).index(prediction)
    confidence = float(probabilities[class_index] * 100)
    return prediction, confidence


if __name__ == "__main__":
    train()

    print("\nType one email message to check if it is Phishing or Safe.\n")
    email_text = input("Enter email text: ").strip()

    if not email_text:
        print("No email text entered.")
    else:
        prediction, confidence = predict_email(email_text)
        print(f"Prediction: {prediction}")
        print(f"Confidence: {confidence:.2f}%")

        if prediction == "Phishing":
            print("Result: This email looks dangerous.")
            print("Advice: Do not click links, download attachments, or share passwords.")
        else:
            print("Result: This email looks safe.")
            print("Advice: Still verify the sender before trusting links or attachments.")
