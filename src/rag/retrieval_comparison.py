"""Compare TF-IDF and semantic retrieval without inventing relevance labels."""

import csv
import json
import time
from pathlib import Path
from statistics import mean
from typing import Any

from .embedding_retriever import EmbeddingRetriever
from .retriever import TfidfRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "phase4" / "retrieval_comparison"
TOP_K_VALUES = (1, 3, 5)


def retrieval_metrics(
    retrieved_documents: list[dict[str, Any]],
    relevant_document_ids: set[str],
    k: int,
) -> dict[str, float | None]:
    """Calculate P@K, R@K, and reciprocal rank for one annotated query."""
    if not relevant_document_ids:
        return {
            f"precision_at_{k}": None,
            f"recall_at_{k}": None,
            "reciprocal_rank": None,
        }
    top_ids = [item["document_id"] for item in retrieved_documents[:k]]
    hits = sum(document_id in relevant_document_ids for document_id in top_ids)
    first_rank = next(
        (rank for rank, document_id in enumerate(top_ids, start=1)
         if document_id in relevant_document_ids),
        None,
    )
    return {
        f"precision_at_{k}": hits / k,
        f"recall_at_{k}": hits / len(relevant_document_ids),
        "reciprocal_rank": 1.0 / first_rank if first_rank is not None else 0.0,
    }


def create_annotation_template(
    queries: list[dict[str, str]], output_path: str | Path
) -> Path:
    """Write queries with blank relevance fields; no document labels are guessed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=["query_id", "query", "relevant_document_ids", "annotation_notes"],
        )
        writer.writeheader()
        for query in queries:
            writer.writerow(
                {
                    "query_id": query["query_id"],
                    "query": query["query"],
                    "relevant_document_ids": "",
                    "annotation_notes": "",
                }
            )
    return path


def load_annotations(path: str | Path) -> dict[str, set[str]]:
    """Read manually assigned comma/semicolon-separated document IDs."""
    annotations: dict[str, set[str]] = {}
    with Path(path).open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            values = row.get("relevant_document_ids", "")
            ids = {part.strip() for part in values.replace(";", ",").split(",") if part.strip()}
            if ids:
                annotations[row["query_id"]] = ids
    return annotations


def _evaluate_method(
    retriever: Any,
    queries: list[dict[str, str]],
    annotations: dict[str, set[str]],
) -> dict[str, Any]:
    by_k: dict[str, Any] = {}
    for k in TOP_K_VALUES:
        latencies: list[float] = []
        metric_values: list[dict[str, float | None]] = []
        for query in queries:
            started = time.perf_counter()
            results = retriever.retrieve(query["query"], top_k=k)
            latencies.append((time.perf_counter() - started) * 1000.0)
            relevant = annotations.get(query["query_id"], set())
            metric_values.append(retrieval_metrics(results, relevant, k))
        labeled = [item for item in metric_values if item["reciprocal_rank"] is not None]
        by_k[str(k)] = {
            "precision_at_k": (
                mean(item[f"precision_at_{k}"] for item in labeled) if labeled else None
            ),
            "recall_at_k": (
                mean(item[f"recall_at_{k}"] for item in labeled) if labeled else None
            ),
            "mrr": mean(item["reciprocal_rank"] for item in labeled) if labeled else None,
            "mean_latency_ms": mean(latencies) if latencies else None,
            "annotated_query_count": len(labeled),
        }
    return {"status": "measured", "top_k": by_k}


def compare_retrievers(
    knowledge_base_path: str | Path,
    queries: list[dict[str, str]],
    annotations: dict[str, set[str]],
    output_directory: str | Path = DEFAULT_OUTPUT_DIR,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
    model_cache_directory: str | Path | None = None,
    minimum_relevance: float = 0.35,
) -> dict[str, Any]:
    """Measure latency and any available annotated retrieval metrics."""
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    knowledge_base = Path(knowledge_base_path).resolve()
    try:
        knowledge_base_reference = knowledge_base.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        knowledge_base_reference = str(knowledge_base)
    comparison: dict[str, Any] = {
        "knowledge_base": knowledge_base_reference,
        "query_count": len(queries),
        "annotated_query_count": sum(
            query["query_id"] in annotations for query in queries
        ),
        "k_values": list(TOP_K_VALUES),
        "methods": {},
        "metric_note": (
            "Metrics are averaged only over manually annotated queries."
            if annotations
            else "Precision@K, Recall@K, and MRR are undefined until query-to-document "
            "relevance annotations are supplied."
        ),
    }
    tfidf = TfidfRetriever(knowledge_base_path, top_k=max(TOP_K_VALUES))
    known_ids = set(tfidf.documents["document_id"].astype(str))
    unknown_ids = {
        document_id
        for relevant_ids in annotations.values()
        for document_id in relevant_ids
        if document_id not in known_ids
    }
    if unknown_ids:
        raise ValueError(
            "Relevance annotations reference unknown document IDs: "
            + ", ".join(sorted(unknown_ids))
        )
    comparison["methods"]["tfidf"] = _evaluate_method(
        tfidf, queries, annotations
    )
    try:
        embedding = EmbeddingRetriever(
            knowledge_base_path,
            top_k=max(TOP_K_VALUES),
            model_name=embedding_model_name,
            device=device,
            model_cache_directory=model_cache_directory,
            minimum_relevance=minimum_relevance,
        )
    except (ImportError, RuntimeError) as exc:
        comparison["methods"]["embedding"] = {
            "status": "not_run",
            "reason": str(exc),
            "top_k": {
                str(k): {
                    "precision_at_k": None,
                    "recall_at_k": None,
                    "mrr": None,
                    "mean_latency_ms": None,
                    "annotated_query_count": 0,
                }
                for k in TOP_K_VALUES
            },
        }
    else:
        comparison["methods"]["embedding"] = _evaluate_method(
            embedding, queries, annotations
        )

    csv_path = output_dir / "retrieval_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as output_file:
        fieldnames = [
            "method", "status", "k", "precision_at_k", "recall_at_k", "mrr",
            "mean_latency_ms", "annotated_query_count", "reason",
        ]
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for method, details in comparison["methods"].items():
            for k, values in details["top_k"].items():
                writer.writerow(
                    {
                        "method": method,
                        "status": details["status"],
                        "k": k,
                        **values,
                        "reason": details.get("reason", ""),
                    }
                )
    (output_dir / "retrieval_metrics.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    return comparison


def main() -> None:
    benchmark_path = PROJECT_ROOT / "data" / "processed" / "rag_hallucination_benchmark.jsonl"
    records = [
        json.loads(line)
        for line in benchmark_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = [
        {"query_id": record["id"], "query": record["question"]}
        for record in records
    ]
    output_dir = DEFAULT_OUTPUT_DIR
    annotation_path = create_annotation_template(
        queries, output_dir / "annotation_template.csv"
    )
    annotations = load_annotations(annotation_path)
    config_path = PROJECT_ROOT / "configs" / "phase4_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    (output_dir / "phase4_config_snapshot.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    result = compare_retrievers(
        PROJECT_ROOT / "data" / "processed" / "knowledge_base.csv",
        queries,
        annotations,
        output_dir,
        embedding_model_name=config["embedding_model_name"],
        device=config["device"],
        model_cache_directory=PROJECT_ROOT / config["model_cache_directory"],
        minimum_relevance=config["semantic_similarity_threshold"],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
