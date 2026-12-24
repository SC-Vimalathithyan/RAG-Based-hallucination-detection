
from __future__ import annotations

import hashlib
import json
import pickle
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase6"
    / "4_4_clean_sentence_text"
)

PRIMARY_FILE = INPUT_DIR / "primary_verifier_inputs.jsonl"
NEI_FILE = INPUT_DIR / "nei_verifier_inputs.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "models" / "phase6" / "fever_baseline"
MODEL_FILE = OUTPUT_DIR / "hallucination_detector.pkl"
METADATA_FILE = OUTPUT_DIR / "training_metadata.json"

LABEL_MAP = {
    "SUPPORTS": "supported",
    "REFUTES": "contradicted",
    "NOT ENOUGH INFO": "unverifiable",
}

DELIMITER = " [EVIDENCE] "


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}"
                ) from exc


def build_training_data():
    texts = []
    labels = []

    primary_count = 0
    nei_count = 0

    # Each alternative evidence set is an independent example.
    for record in load_jsonl(PRIMARY_FILE):
        split = record.get("split")

        if split not in {"train", "paper_dev", "paper_test"}:
            raise ValueError(f"Unexpected split: {split}")

        if split != "train":
            continue

        if record.get("input_type") != "primary_verifier":
            raise ValueError("Unexpected primary input type.")

        source_label = record.get("source_label")

        if source_label not in ("SUPPORTS", "REFUTES"):
            raise ValueError(f"Invalid primary label: {source_label}")

        claim = record["claim"].strip()
        evidence_items = record.get("evidence", [])

        if not claim or not evidence_items:
            raise ValueError("Primary example has missing claim/evidence.")

        passages = []

        for item in evidence_items:
            passage = item.get("text", "").strip()

            if not passage:
                raise ValueError("Empty evidence passage in primary input.")

            passages.append(passage)

        evidence = DELIMITER.join(passages)
        model_input = claim + DELIMITER + evidence

        texts.append(model_input)
        labels.append(LABEL_MAP[source_label])
        primary_count += 1

    # NEI examples use empty evidence, as specified by the protocol.
    for record in load_jsonl(NEI_FILE):
        split = record.get("split")

        if split not in {"train", "paper_dev", "paper_test"}:
            raise ValueError(f"Unexpected split: {split}")

        if split != "train":
            continue

        if record.get("input_type") != "nei_verifier_only":
            raise ValueError("Unexpected NEI input type.")

        if record.get("source_label") != "NOT ENOUGH INFO":
            raise ValueError("Invalid NEI label.")

        if record.get("evidence"):
            raise ValueError("NEI training example must have empty evidence.")

        claim = record["claim"].strip()

        if not claim:
            raise ValueError("NEI example has an empty claim.")

        texts.append(claim + DELIMITER)
        labels.append("unverifiable")
        nei_count += 1

    if not texts:
        raise ValueError("No training examples were loaded.")

    if set(labels) != {"supported", "contradicted", "unverifiable"}:
        raise ValueError("Training data does not contain all three classes.")

    return texts, labels, primary_count, nei_count


def main():
    if not PRIMARY_FILE.is_file() or not NEI_FILE.is_file():
        raise FileNotFoundError(
            "Required clean FEVER adapter files were not found."
        )

    print("Loading FEVER training examples...")

    texts, labels, primary_count, nei_count = build_training_data()

    class_counts = dict(sorted(Counter(labels).items()))

    print(f"Primary alternative-set examples: {primary_count}")
    print(f"NEI examples: {nei_count}")
    print(f"Total training examples: {len(texts)}")
    print(f"Class distribution: {class_counts}")

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="word",
                lowercase=True,
                ngram_range=(1, 2),
                max_features=5000,
                min_df=1,
                max_df=1.0,
                stop_words=None,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=3000,
                random_state=42,
                solver="lbfgs",
            ),
        ),
    ])

    print("\nTraining FEVER-specific TF-IDF + Logistic Regression...")

    pipeline.fit(texts, labels)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with MODEL_FILE.open("wb") as file:
        pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)

    metadata = {
        "experiment": "Phase 6 FEVER verifier baseline",
        "training_split": "train",
        "evaluation_splits_used_for_training": [],
        "random_state": 42,
        "training_examples": len(texts),
        "primary_alternative_set_examples": primary_count,
        "nei_examples": nei_count,
        "class_distribution": class_counts,
        "label_mapping": LABEL_MAP,
        "input_format": "claim + [EVIDENCE] + evidence",
        "alternative_evidence_policy": (
            "Each alternative evidence set is an independent example."
        ),
        "nei_policy": "Empty evidence for NOT ENOUGH INFO examples.",
        "tfidf_parameters": {
        "analyzer": "word",
        "lowercase": True,
        "ngram_range": [1, 2],
        "max_features": 5000,
        "min_df": 1,
        "max_df": 1.0,
        "stop_words": None,
        "sublinear_tf": True,
    },

        "logistic_regression_parameters": {
            "C": 1.0,
            "class_weight": "balanced",
            "max_iter": 3000,
            "random_state": 42,
            "solver": "lbfgs",
        },
        "vocabulary_size": len(
            pipeline.named_steps["tfidf"].vocabulary_
        ),
        "model_classes": pipeline.named_steps["clf"].classes_.tolist(),
        "input_files": {
            PRIMARY_FILE.name: sha256_file(PRIMARY_FILE),
            NEI_FILE.name: sha256_file(NEI_FILE),
        },
        "model_file": MODEL_FILE.name,
        "model_sha256": sha256_file(MODEL_FILE),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nTraining completed.")
    print(f"Model: {MODEL_FILE}")
    print(f"Metadata: {METADATA_FILE}")
    print(f"Vocabulary size: {metadata['vocabulary_size']}")
    print(f"Classes: {metadata['model_classes']}")
    print("\nNo development or test records were used for fitting.")


if __name__ == "__main__":
    main()

