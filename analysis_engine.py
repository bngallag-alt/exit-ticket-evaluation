from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


@dataclass
class AnalysisConfig:
    lesson_topic: str
    key_concepts: list[str]
    misconception_keywords: list[str]
    confusion_signals: list[str]


IGNORE_COLUMNS = {
    "timestamp",
    "student name",
    "name",
    "email",
    "student id",
    "id",
    "period",
    "class period",
    "class",
    "section",
}


def load_config(config_path: str) -> AnalysisConfig:
    cfg = pd.read_json(config_path, typ="series")
    return AnalysisConfig(
        lesson_topic=str(cfg.get("lesson_topic", "Exit Ticket Lesson")),
        key_concepts=[str(x).strip().lower() for x in cfg.get("key_concepts", [])],
        misconception_keywords=[str(x).strip().lower() for x in cfg.get("misconception_keywords", [])],
        confusion_signals=[str(x).strip().lower() for x in cfg.get("confusion_signals", [])],
    )


def load_responses(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def detect_period_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        c = col.strip().lower()
        if "period" in c or c in {"class", "section"}:
            return col
    return None


def detect_question_columns(df: pd.DataFrame) -> list[str]:
    question_cols = []
    for col in df.columns:
        normalized = col.strip().lower()
        if normalized in IGNORE_COLUMNS:
            continue
        if normalized.startswith("q"):
            question_cols.append(col)
            continue
        # Keep free-response columns with enough text variation
        sample = df[col].dropna().astype(str).str.strip()
        if sample.empty:
            continue
        avg_len = sample.str.len().mean()
        if avg_len >= 12:
            question_cols.append(col)
    return question_cols


def _normalize(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _fuzzy_match(phrase: str, text: str, threshold: float = 0.82) -> bool:
    phrase = _normalize(phrase)
    text = _normalize(text)
    if not phrase or not text:
        return False
    if phrase in text:
        return True

    words = text.split()
    p_words = phrase.split()
    n = len(p_words)
    if not words or n == 0:
        return False

    window_sizes = {max(1, n - 1), n, n + 1}
    for w in window_sizes:
        if w > len(words):
            continue
        for i in range(0, len(words) - w + 1):
            segment = " ".join(words[i : i + w])
            if SequenceMatcher(None, phrase, segment).ratio() >= threshold:
                return True
    return SequenceMatcher(None, phrase, text).ratio() >= threshold


def build_combined_response(df: pd.DataFrame, question_columns: list[str]) -> pd.Series:
    text_df = df[question_columns].fillna("").astype(str)
    return text_df.apply(lambda row: " ".join([x for x in row if x.strip()]), axis=1)


def concept_coverage(responses: pd.Series, concepts: list[str]) -> dict[str, float]:
    if responses.empty:
        return {concept: 0.0 for concept in concepts}
    rates: dict[str, float] = {}
    total = len(responses)
    for concept in concepts:
        count = responses.apply(lambda t: _fuzzy_match(concept, t)).sum()
        rates[concept] = round(100.0 * count / total, 1)
    return rates


def misconception_rates(responses: pd.Series, misconceptions: list[str]) -> dict[str, float]:
    if responses.empty:
        return {m: 0.0 for m in misconceptions}
    total = len(responses)
    rates = {}
    for misconception in misconceptions:
        count = responses.apply(lambda t: _fuzzy_match(misconception, t, threshold=0.78)).sum()
        rates[misconception] = round(100.0 * count / total, 1)
    return rates


def confusion_rate(responses: pd.Series, confusion_signals: list[str]) -> float:
    if responses.empty:
        return 0.0
    count = responses.apply(
        lambda t: any(_fuzzy_match(sig, t, threshold=0.85) or sig in t.lower() for sig in confusion_signals)
    ).sum()
    return round(100.0 * count / len(responses), 1)


def _sentence_embeddings(texts: list[str]) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        return np.array(model.encode(texts, show_progress_bar=False, convert_to_numpy=True))
    except Exception:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        return vectorizer.fit_transform(texts).toarray()


def cluster_responses(responses: pd.Series, min_clusters: int = 2, max_clusters: int = 5) -> list[dict[str, Any]]:
    texts = [t for t in responses.tolist() if str(t).strip()]
    if len(texts) < 2:
        return [{"label": "Cluster 1", "size": len(texts), "examples": texts[:3]}] if texts else []

    X = _sentence_embeddings(texts)
    upper = min(max_clusters, len(texts) - 1)
    lower = min(min_clusters, upper)
    if upper < 2:
        return [{"label": "Cluster 1", "size": len(texts), "examples": texts[:3]}]

    best_k = 2
    best_score = -1.0
    for k in range(lower, upper + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(X, labels)
        if score > best_score:
            best_score = score
            best_k = k

    final_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = final_model.fit_predict(X)

    clusters: list[dict[str, Any]] = []
    for cid in sorted(set(labels)):
        idxs = [i for i, label in enumerate(labels) if label == cid]
        cluster_texts = [texts[i] for i in idxs]
        clusters.append(
            {
                "label": f"Cluster {cid + 1}",
                "size": len(cluster_texts),
                "examples": cluster_texts[:3],
            }
        )
    clusters.sort(key=lambda c: c["size"], reverse=True)
    return clusters


def generate_warmup_questions(missing_concepts: list[str], misconception_rates_map: dict[str, float], topic: str) -> list[str]:
    questions: list[str] = []
    for concept in missing_concepts[:2]:
        questions.append(f"How would you explain {concept.title()} in your own words?")

    high_misconceptions = [m for m, rate in misconception_rates_map.items() if rate > 0][:2]
    for misconception in high_misconceptions:
        questions.append(f"Why is this statement inaccurate: '{misconception}'?")

    if len(questions) < 3:
        questions.append(f"How does {topic} connect to checks and balances in government?")

    return questions[:3]


def run_analysis(df: pd.DataFrame, config: AnalysisConfig) -> dict[str, Any]:
    q_cols = detect_question_columns(df)
    if not q_cols:
        raise ValueError("No question columns were detected in the CSV file.")

    responses = build_combined_response(df, q_cols)

    concept_rates = concept_coverage(responses, config.key_concepts)
    missing = [c for c, pct in concept_rates.items() if pct < 40.0]
    misconceptions = misconception_rates(responses, config.misconception_keywords)
    confusion = confusion_rate(responses, config.confusion_signals)
    clusters = cluster_responses(responses)
    warmups = generate_warmup_questions(missing, misconceptions, config.lesson_topic)

    misconception_any = round(sum(misconceptions.values()) / len(misconceptions), 1) if misconceptions else 0.0

    return {
        "question_columns": q_cols,
        "num_responses": int(len(df)),
        "concept_coverage": concept_rates,
        "missing_concepts": missing,
        "misconceptions": misconceptions,
        "confusion_rate": confusion,
        "misconception_rate": misconception_any,
        "clusters": clusters,
        "warmup_questions": warmups,
    }
