#!/usr/bin/env python3
"""
Find model results for fake-news classification on LIAR.

This script is designed to discover and report reproducible model performance
numbers from a common LIAR pipeline. It does not compare against paper tables.

Usage:
  python3 -m venv .venv && source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
  pip install -r requirements.txt
  python verify_paper_results.py
  python verify_paper_results.py --label-mode multiclass
  python verify_paper_results.py --with-lstm   # needs: pip install tensorflow
  python verify_paper_results.py --with-bert   # needs: pip install torch transformers
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

LIAR_BASE = "https://raw.githubusercontent.com/tfs4/liar_dataset/master"


def download_liar(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train.tsv", "valid.tsv", "test.tsv"):
        dest = data_dir / name
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        url = f"{LIAR_BASE}/{name}"
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)


def read_liar_tsv(path: Path) -> pd.DataFrame:
    """LIAR has no header row; columns match the original dataset spec."""
    cols = [
        "id",
        "label",
        "statement",
        "subject",
        "speaker",
        "job",
        "state",
        "party",
        "barely_true_ct",
        "false_ct",
        "half_true_ct",
        "mostly_true_ct",
        "pants_fire_ct",
        "context",
    ]
    try:
        df = pd.read_csv(path, sep="\t", header=None, names=cols, on_bad_lines="skip")
    except TypeError:
        df = pd.read_csv(path, sep="\t", header=None, names=cols, error_bad_lines=False, warn_bad_lines=False)
    df["statement"] = df["statement"].fillna("").astype(str)
    return df


def build_y(labels: pd.Series, mode: str) -> np.ndarray:
    lab = labels.str.lower().str.strip()
    if mode == "multiclass":
        classes = ["pants-fire", "false", "barely-true", "half-true", "mostly-true", "true"]
        mapping = {c: i for i, c in enumerate(classes)}
        return np.array([mapping[x] for x in lab], dtype=np.int64)
    if mode == "binary_strict":
        # fake = clear falsehoods only
        fake = {"pants-fire", "false"}
        y = lab.isin(fake).astype(np.int64)
        return y.values
    if mode == "binary_relaxed":
        # fake = Politifact "mostly false" side of the spectrum
        fake = {"pants-fire", "false", "barely-true"}
        y = lab.isin(fake).astype(np.int64)
        return y.values
    raise ValueError(f"Unknown label mode: {mode}")


def tfidf_features(
    texts_train: List[str],
    texts_test: List[str],
    metadata_train: pd.DataFrame,
    metadata_test: pd.DataFrame,
    max_features: int,
    include_metadata: bool,
) -> Tuple[csr_matrix, csr_matrix]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder

    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        dtype=np.float64,
    )
    Xtr = vec.fit_transform(texts_train)
    Xte = vec.transform(texts_test)

    if not include_metadata:
        return Xtr, Xte

    meta_cols = ["subject", "party", "state"]
    for c in meta_cols:
        metadata_train[c] = metadata_train[c].fillna("unknown").astype(str)
        metadata_test[c] = metadata_test[c].fillna("unknown").astype(str)

    try:
        ohe = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            max_categories=50,
        )
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)
    Mtr = ohe.fit_transform(metadata_train[meta_cols])
    Mte = ohe.transform(metadata_test[meta_cols])
    return hstack([Xtr, Mtr], format="csr"), hstack([Xte, Mte], format="csr")


def dense_via_projection(Xtr: csr_matrix, Xte: csr_matrix, n_components: int) -> Tuple[np.ndarray, np.ndarray]:
    """Reduce sparse TF-IDF to a small dense matrix without eigen-decomposition (more portable than TruncatedSVD)."""
    from sklearn.random_projection import SparseRandomProjection

    n = min(int(n_components), int(Xtr.shape[1]), max(2, int(Xtr.shape[0]) - 1))
    n = max(2, n)
    rp = SparseRandomProjection(n_components=n, random_state=42, dense_output=True)
    return rp.fit_transform(Xtr), rp.transform(Xte)


def run_sklearn_models(
    X_train: csr_matrix,
    X_test: csr_matrix,
    y_train: np.ndarray,
    y_test: np.ndarray,
    label_mode: str,
) -> List[Dict[str, float]]:
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        RandomForestClassifier,
        StackingClassifier,
        VotingClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier

    try:
        from xgboost import XGBClassifier

        _HAS_XGB = True
    except Exception as e:  # noqa: BLE001 — import can fail for missing libomp, etc.
        XGBClassifier = None  # type: ignore[misc, assignment]
        _HAS_XGB = False
        print(f"Note: XGBoost not available ({e!r}); using HistGradientBoostingClassifier as a stand-in.", file=sys.stderr)

    average = "binary" if label_mode.startswith("binary") else "macro"

    def eval_one(name: str, fit_predict) -> Dict[str, float]:
        y_pred = fit_predict()
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average=average, zero_division=0)
        return {"model": name, "accuracy": acc, "f1": f1}

    results: List[Dict[str, float]] = []

    # Logistic Regression
    results.append(
        eval_one(
            "Logistic Regression",
            lambda: LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
                solver="saga",
                n_jobs=1,
            )
            .fit(X_train, y_train)
            .predict(X_test),
        )
    )

    # Naive Bayes (needs non-negative features; TF-IDF here is non-negative)
    results.append(
        eval_one(
            "Naive Bayes",
            lambda: MultinomialNB(alpha=0.1).fit(X_train, y_train).predict(X_test),
        )
    )

    # Primal (dual=False) LinearSVC has segfaulted on some macOS + sklearn combos for n_samples < n_features;
    # dual=True is the supported path here (margin-based linear classifier).
    results.append(
        eval_one(
            "SVM",
            lambda: LinearSVC(class_weight="balanced", dual=True, max_iter=8000, random_state=42)
            .fit(X_train, y_train)
            .predict(X_test),
        )
    )

    results.append(
        eval_one(
            "Decision Tree",
            lambda: DecisionTreeClassifier(
                max_depth=24, class_weight="balanced", random_state=42
            )
            .fit(X_train, y_train)
            .predict(X_test),
        )
    )

    results.append(
        eval_one(
            "Random Forest",
            lambda: RandomForestClassifier(
                n_estimators=200,
                max_depth=None,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=1,
            )
            .fit(X_train, y_train)
            .predict(X_test),
        )
    )

    results.append(
        eval_one(
            "KNN",
            lambda: KNeighborsClassifier(n_neighbors=11, metric="cosine", algorithm="brute", n_jobs=1)
            .fit(X_train, y_train)
            .predict(X_test),
        )
    )

    if _HAS_XGB:
        results.append(
            eval_one(
                "XGBoost",
                lambda: XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.9,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=42,
                    tree_method="hist",
                    n_jobs=1,
                    eval_metric="logloss",
                )
                .fit(X_train, y_train)
                .predict(X_test),
            )
        )
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier

        X_train_h, X_test_h = dense_via_projection(X_train, X_test, n_components=400)
        X_train_h2, X_val_h, y_train_h2, y_val_h = train_test_split(
            X_train_h, y_train, test_size=0.1, stratify=y_train, random_state=42
        )

        results.append(
            eval_one(
                "XGBoost",
                lambda: HistGradientBoostingClassifier(
                    max_iter=400,
                    max_depth=12,
                    learning_rate=0.06,
                    l2_regularization=1.0,
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.12,
                    n_iter_no_change=20,
                )
                .fit(X_train_h2, y_train_h2)
                .predict(X_test_h),
            )
        )

    X_train_d, X_test_d = dense_via_projection(X_train, X_test, n_components=256)
    X_train_d2, X_val_d, y_train2, y_val = train_test_split(
        X_train_d, y_train, test_size=0.1, stratify=y_train, random_state=42
    )

    results.append(
        eval_one(
            "Gradient Boosting",
            lambda: GradientBoostingClassifier(random_state=42, max_depth=3, n_estimators=200).fit(
                X_train_d2, y_train2
            ).predict(X_test_d),
        )
    )

    results.append(
        eval_one(
            "ANN",
            lambda: MLPClassifier(
                hidden_layer_sizes=(128, 64),
                max_iter=40,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                random_state=42,
            )
            .fit(X_train_d2, y_train2)
            .predict(X_test_d),
        )
    )

    # Ensembles: combine strong sparse-friendly learners (run after individual baselines).
    lr_sparse = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
        solver="saga",
        n_jobs=1,
    )
    svc_sparse = LinearSVC(class_weight="balanced", dual=True, max_iter=8000, random_state=42)
    rf_sparse = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    nb_sparse = MultinomialNB(alpha=0.1)

    results.append(
        eval_one(
            "Ensemble: Voting (hard)",
            lambda: VotingClassifier(
                estimators=[("lr", lr_sparse), ("svc", svc_sparse), ("rf", rf_sparse)],
                voting="hard",
                n_jobs=1,
            )
            .fit(X_train, y_train)
            .predict(X_test),
        )
    )

    results.append(
        eval_one(
            "Ensemble: Voting (soft)",
            lambda: VotingClassifier(
                estimators=[("lr", lr_sparse), ("nb", nb_sparse), ("rf", rf_sparse)],
                voting="soft",
                n_jobs=1,
            )
            .fit(X_train, y_train)
            .predict(X_test),
        )
    )

    results.append(
        eval_one(
            "Ensemble: Stacking (LR meta)",
            lambda: StackingClassifier(
                estimators=[("lr", lr_sparse), ("nb", nb_sparse), ("svc", svc_sparse)],
                final_estimator=LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                    solver="saga",
                    n_jobs=1,
                ),
                cv=3,
                n_jobs=1,
            )
            .fit(X_train, y_train)
            .predict(X_test),
        )
    )

    return results


def run_lstm_models(
    texts_train: List[str],
    texts_test: List[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    label_mode: str,
) -> List[Dict[str, float]]:
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import TextVectorization
    except ImportError:
        print("Skipping LSTM / Bi-LSTM: tensorflow not installed.", file=sys.stderr)
        return []

    average = "binary" if label_mode.startswith("binary") else "macro"

    from sklearn.metrics import accuracy_score, f1_score

    maxlen = 120
    vocab = 20000

    tv = TextVectorization(max_tokens=vocab, output_sequence_length=maxlen, ngrams=1)
    raw_train = tf.constant(texts_train)
    raw_test = tf.constant(texts_test)
    tv.adapt(raw_train)

    def build_lstm(bidirectional: bool):
        inp = layers.Input(shape=(1,), dtype=tf.string)
        x = layers.Lambda(lambda t: tv(t))(inp)
        x = layers.Embedding(vocab + 1, 64, mask_zero=True)(x)
        lstm = layers.LSTM(64, dropout=0.2)
        if bidirectional:
            x = layers.Bidirectional(lstm)(x)
        else:
            x = lstm(x)
        x = layers.Dense(32, activation="relu")(x)
        out = layers.Dense(1 if average == "binary" else len(np.unique(y_train)), activation="sigmoid" if average == "binary" else "softmax")(x)
        m = models.Model(inp, out)
        if average == "binary":
            m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        else:
            m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return m

    es = EarlyStopping(patience=2, restore_best_weights=True, monitor="val_loss")

    def train_predict(bi: bool) -> np.ndarray:
        m = build_lstm(bi)
        m.fit(
            raw_train,
            y_train,
            validation_split=0.1,
            epochs=8,
            batch_size=32,
            callbacks=[es],
            verbose=0,
        )
        p = m.predict(raw_test, batch_size=64, verbose=0)
        if average == "binary":
            return (p.ravel() >= 0.5).astype(np.int64)
        return np.argmax(p, axis=1)

    out: List[Dict[str, float]] = []
    y_pred = train_predict(False)
    out.append(
        {
            "model": "LSTM",
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, average=average, zero_division=0)),
        }
    )
    y_pred = train_predict(True)
    out.append(
        {
            "model": "Bi-LSTM",
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, average=average, zero_division=0)),
        }
    )
    return out


def run_bert(
    texts_train: List[str],
    texts_test: List[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    label_mode: str,
    max_train: int,
) -> List[Dict[str, float]]:
    try:
        import torch
        from sklearn.metrics import accuracy_score, f1_score
        from torch.utils.data import Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
    except ImportError:
        print("Skipping BERT: torch/transformers not installed.", file=sys.stderr)
        return []

    average = "binary" if label_mode.startswith("binary") else "macro"
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class TD(Dataset):
        def __init__(self, texts, labels):
            self.texts = texts
            self.labels = labels

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, i):
            t = tokenizer(
                self.texts[i],
                truncation=True,
                padding="max_length",
                max_length=128,
                return_tensors="pt",
            )
            item = {k: v.squeeze(0) for k, v in t.items()}
            item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
            return item

    n_classes = 1 if average == "binary" else len(np.unique(y_train))
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=max(2, n_classes))

    idx = np.arange(len(texts_train))
    if max_train < len(idx):
        rng = np.random.default_rng(42)
        idx = rng.choice(idx, size=max_train, replace=False)

    train_ds = TD([texts_train[i] for i in idx], y_train[idx])
    test_ds = TD(texts_test, y_test)

    training_args = TrainingArguments(
        output_dir=str(Path(__file__).parent / "_bert_out"),
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=50,
        report_to=[],
    )

    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds)
    trainer.train()

    preds = trainer.predict(test_ds).predictions
    if preds.ndim == 2 and preds.shape[1] > 1:
        y_pred = np.argmax(preds, axis=1)
    else:
        logits = preds.squeeze()
        y_pred = (logits >= 0).astype(np.int64) if average == "binary" else np.argmax(preds, axis=1)

    return [
        {
            "model": "BERT",
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, average=average, zero_division=0)),
        }
    ]


def main() -> int:
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument(
        "--label-mode",
        choices=["binary_relaxed", "binary_strict", "multiclass"],
        default="binary_relaxed",
        help="How LIAR labels are mapped for result discovery.",
    )
    parser.add_argument("--max-features", type=int, default=12000)
    parser.add_argument(
        "--with-metadata-features",
        action="store_true",
        help="Concatenate one-hot subject/party/state (can help accuracy; not used in the default reproducible baseline).",
    )
    parser.add_argument("--with-lstm", action="store_true")
    parser.add_argument("--with-bert", action="store_true")
    parser.add_argument("--bert-max-train", type=int, default=4000, help="Subsample training for BERT speed.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    download_liar(args.data_dir)
    train_df = read_liar_tsv(args.data_dir / "train.tsv")
    test_df = read_liar_tsv(args.data_dir / "test.tsv")

    y_train = build_y(train_df["label"], args.label_mode)
    y_test = build_y(test_df["label"], args.label_mode)

    texts_train = train_df["statement"].tolist()
    texts_test = test_df["statement"].tolist()

    X_train, X_test = tfidf_features(
        texts_train,
        texts_test,
        train_df,
        test_df,
        max_features=args.max_features,
        include_metadata=args.with_metadata_features,
    )

    print(f"Label mode: {args.label_mode}")
    print(f"Train size={len(train_df)}  Test size={len(test_df)}  X_train shape={X_train.shape!r}")

    rows = run_sklearn_models(X_train, X_test, y_train, y_test, args.label_mode)
    if args.with_lstm:
        rows.extend(run_lstm_models(texts_train, texts_test, y_train, y_test, args.label_mode))
    if args.with_bert:
        rows.extend(
            run_bert(texts_train, texts_test, y_train, y_test, args.label_mode, args.bert_max_train)
        )

    rows = sorted(rows, key=lambda r: (r["f1"], r["accuracy"]), reverse=True)

    print("\n=== Discovered results (sorted by F1, then accuracy) ===")
    for r in rows:
        print(f"{r['model']:22s}  accuracy={r['accuracy']:.4f}  f1={r['f1']:.4f}")

    if rows:
        best = rows[0]
        print(
            f"\nBest model in this run: {best['model']}  "
            f"(accuracy={best['accuracy']:.4f}, f1={best['f1']:.4f})"
        )

    if args.json_out:
        args.json_out.write_text(json.dumps(rows, indent=2))
        print(f"\nWrote {args.json_out}")

    print("\nUse this output to identify strong-performing baselines before deeper tuning.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
