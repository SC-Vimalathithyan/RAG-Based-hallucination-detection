# Phase 2: Dataset Construction and Evaluation Benchmark

## 1. Objective

The objective of Phase 2 is to construct a controlled dataset and knowledge base for developing and testing the RAG-based hallucination detection system.

The dataset provides examples of claims that are:

- Supported by the supplied evidence.
- Contradicted by the supplied evidence.
- Unverifiable using the supplied evidence.

The benchmark is designed to support the development of retrieval, claim extraction, classification, and evidence-verification components in subsequent phases.

The dataset is a controlled development prototype. It is not a publication-ready gold-standard benchmark.

## 2. Dataset Overview

The initial dataset contains two related representations:

1. A record-level RAG benchmark, where each record contains a question, context, answer, and one or more claims.
2. A claim-level dataset, where each individual claim is represented as a separate row for machine-learning experiments.

### Dataset statistics

| Component | Count |
|---|---:|
| Benchmark records | 35 |
| Claim-level samples | 44 |
| Knowledge-base documents | 11 |
| Subject domains | 9 |
| Verification classes | 3 |

The difference between 35 benchmark records and 44 claim-level samples occurs because some benchmark records contain multiple claims.

## 3. Dataset Structure

The project maintains the following dataset files:

```text
data/
├── evaluation/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── processed/
│   ├── rag_hallucination_benchmark.jsonl
│   ├── claim_level_dataset.csv
│   └── knowledge_base.csv
│
└── README/
    └── DATASET_README.md
```

### 3.1 Record-level benchmark

The record-level benchmark is stored in JSONL format.

Each JSONL line represents one RAG evaluation record.

The schema includes:

| Field | Description |
|---|---|
| `id` | Unique benchmark record identifier |
| `domain` | Subject domain |
| `question` | Input question |
| `context` | Supplied evidence context |
| `answer` | Answer associated with the record |
| `claims` | List of individual claims and their labels |
| `split` | Record-level dataset split |

Each claim inside the `claims` array contains:

| Field | Description |
|---|---|
| `claim_id` | Claim identifier within the record |
| `text` | Claim statement |
| `label` | Verification label |

Example:

```json
{
  "id": "rag_001",
  "domain": "astronomy",
  "question": "What does Earth orbit?",
  "context": "Earth orbits the Sun once approximately every 365.25 days.",
  "answer": "Earth orbits the Sun.",
  "claims": [
    {
      "claim_id": "c1",
      "text": "Earth orbits the Sun.",
      "label": "supported"
    }
  ],
  "split": "train"
}
```

### 3.2 Claim-level dataset

The claim-level dataset is stored in:

`data/processed/claim_level_dataset.csv`

It contains one row per claim.

Its columns are:

- `record_id`
- `domain`
- `question`
- `context`
- `answer`
- `claim_id`
- `claim`
- `label`
- `split`

This representation is used by the baseline machine-learning classifier.

## 4. Verification Labels

The dataset uses three classes.

### 4.1 Supported

A claim is labelled `supported` when the supplied context provides information that supports the claim.

Example:

**Context:** Earth orbits the Sun once approximately every 365.25 days.

**Claim:** Earth orbits the Sun.

**Label:** `supported`

### 4.2 Contradicted

A claim is labelled `contradicted` when the supplied context provides information that conflicts with the claim.

Example:

**Context:** Earth orbits the Sun.

**Claim:** Earth orbits the Moon.

**Label:** `contradicted`

### 4.3 Unverifiable

A claim is labelled `unverifiable` when the supplied context does not establish whether the claim is correct or incorrect.

Example:

**Context:** Earth orbits the Sun.

**Claim:** Earth has exactly seven continents.

**Label:** `unverifiable`

An unverifiable claim must not automatically be treated as false. The label describes the relationship between the claim and the supplied evidence, not necessarily the truth of the claim in the real world.

## 5. Subject Domains

The initial benchmark covers nine subject domains.

The domains are intended to provide controlled examples across different types of factual information rather than focusing on a single topic.

The domain field is retained in both record-level and claim-level representations to support domain-wise analysis in later experiments.

The exact domain distribution should be calculated from the dataset before reporting per-domain counts.

## 6. Dataset Splitting

The record-level benchmark is divided into training, validation, and test sets.

The current record-level split contains:

| Split | Records | Approximate proportion |
|---|---:|---:|
| Train | 24 | 68.57% |
| Validation | 5 | 14.29% |
| Test | 6 | 17.14% |
| **Total** | **35** | **100%** |

The corresponding claim-level CSV contains a separate split assignment used by the baseline classifier.

### Claim-level baseline split

| Split | Claims |
|---|---:|
| Train | 30 |
| Validation | 7 |
| Test | 7 |
| **Total** | **44** |

These two split summaries represent different dataset-level views and must not be interchanged.

The baseline classifier's evaluation uses the claim-level split.

## 7. Claim-Level Class Distribution

The claim-level dataset contains the following class distribution:

| Label | Number of claims | Percentage |
|---|---:|---:|
| Supported | 21 | 47.73% |
| Contradicted | 10 | 22.73% |
| Unverifiable | 13 | 29.55% |
| **Total** | **44** | **100%** |

### Distribution by split

| Split | Supported | Contradicted | Unverifiable | Total |
|---|---:|---:|---:|---:|
| Train | 15 | 6 | 9 | 30 |
| Validation | 4 | 1 | 2 | 7 |
| Test | 2 | 3 | 2 | 7 |
| **Total** | **21** | **10** | **13** | **44** |

The class distribution is not perfectly balanced. This is an important consideration when interpreting classification accuracy and other evaluation metrics.

## 8. Knowledge Base

The initial knowledge base contains 11 documents.

It is stored in:

`data/processed/knowledge_base.csv`

These documents provide the reference information used by the retrieval system.

The knowledge base is used by:

- TF-IDF retrieval in Phase 3.
- Embedding-based retrieval in Phase 4.
- Semantic relevance filtering.
- Sentence-level NLI evidence verification.

The knowledge base and benchmark are related, but they serve different purposes.

The benchmark contains questions, contexts, answers, and labelled claims. The knowledge base contains the documents from which the RAG system retrieves evidence.

The initial knowledge base is small and controlled to support prototype development.

## 9. Baseline Machine-Learning Dataset

The claim-level dataset is used to train the initial baseline hallucination classifier.

### Model architecture

The baseline uses:

**TF-IDF Vectorizer + Logistic Regression**

The model receives a combined text input containing a claim and its evidence:

```text
claim [EVIDENCE] evidence
```

### TF-IDF configuration

- Maximum features: 5,000
- N-gram range: (1, 2)
- Sublinear term frequency: enabled

### Logistic Regression configuration

- Class weighting: balanced
- Maximum iterations: 3,000
- Random state: 42
- Solver: lbfgs

### Model output

The classifier predicts one of:

- `supported`
- `contradicted`
- `unverifiable`

It also returns class probability scores.

These scores are model outputs and should not be interpreted as calibrated probabilities of factual correctness.

## 10. Baseline Evaluation Results

The existing baseline evaluation metadata reports:

| Metric | Result |
|---|---:|
| Training claims | 30 |
| Validation claims | 7 |
| Test claims | 7 |
| Validation accuracy | 28.57% |
| Test accuracy | 14.29% |

The evaluation records are stored in:

```text
models/baseline/evaluation/
├── metadata.json
└── EVALUATION.md
```

### Interpretation

The baseline's validation and test accuracy are low.

The test set contains only seven claims, meaning a single prediction changes the accuracy by approximately 14.29 percentage points.

Therefore:

- The baseline is suitable as an initial comparison model.
- The measured accuracy is not sufficient to establish general hallucination-detection effectiveness.
- The results should not be presented as evidence of production-level performance.
- Later experiments should include larger and independently validated evaluation datasets.

The original baseline model is retained for comparison with the subsequent verification approaches.

## 11. Dataset Quality and Integrity Checks

The claim-level dataset was inspected to verify its basic structural consistency.

The checks included:

1. Confirming the expected CSV columns.
2. Checking the training, validation, and test split distribution.
3. Checking the label distribution.
4. Identifying duplicate claim samples.
5. Checking missing values in important fields.

### Observed audit results

| Check | Result |
|---|---:|
| Claim-level rows | 44 |
| Duplicate `(record_id, claim_id)` rows | 0 |
| Missing claim values | 0 |
| Missing context values | 0 |
| Missing label values | 0 |
| Missing split values | 0 |

The JSONL benchmark schema was also inspected. Labels are stored inside the nested `claims` array rather than as a top-level `label` field.

These checks establish basic structural consistency. They do not establish that every factual statement or annotation is independently correct.

## 12. Dataset Limitations

The initial benchmark has several limitations.

### 12.1 Small dataset size

The benchmark contains only 35 records and 44 claim-level samples.

This is insufficient for drawing strong conclusions about performance across broad subject domains.

### 12.2 Controlled examples

The dataset was created for controlled prototype development.

It should not be described as a large-scale, independently validated factuality benchmark.

### 12.3 Annotation reliability

The current dataset requires further independent factual review and annotation validation.

Labels should be checked against the supplied context and reliable external sources where appropriate.

### 12.4 Limited knowledge-base coverage

The knowledge base contains only 11 documents. Some claims may be unverifiable simply because the required information is absent.

### 12.5 Retrieval relevance annotations

The current benchmark does not provide independently reviewed query-to-document relevance judgments.

Consequently, retrieval metrics such as Precision@K, Recall@K, and Mean Reciprocal Rank (MRR) must not be reported as validated results until relevance annotations are created and reviewed.

### 12.6 Generalization limitations

A classifier trained on a small controlled dataset may learn dataset-specific text patterns instead of robust evidence-verification behavior.

Its performance should be evaluated on larger and independently constructed test data.

## 13. Future Dataset Improvements

The following improvements are recommended for future research experiments:

1. Expand the knowledge base with additional reliable documents.
2. Increase the number of benchmark records and claim-level samples.
3. Include more varied examples of supporting, contradictory, and insufficient evidence.
4. Validate claims and labels against trustworthy sources.
5. Introduce independent human annotation and disagreement resolution.
6. Create query-to-document relevance annotations for retrieval evaluation.
7. Use source- or topic-aware splits to reduce information leakage.
8. Keep expanded datasets versioned separately from the original prototype.
9. Avoid using held-out test labels to tune thresholds or model parameters.

Any expanded dataset should preserve document identifiers, source information, and annotation provenance.

## 14. Relationship to Subsequent Phases

| Phase | Dependency on Phase 2 |
|---|---|
| Phase 3 | Uses the knowledge base and existing baseline classifier. |
| Phase 4 | Uses the knowledge base and labelled benchmark for prototype validation. |
| Phase 5 | Uses the baseline classifier alongside evidence-grounded verification. |
| Phase 6 | Uses the benchmark as an initial evaluation resource, subject to its limitations. |

The original dataset remains unchanged so that later experiments can be compared against the same development benchmark.

## 15. Conclusion

Phase 2 established the initial controlled dataset and knowledge base for the RAG-based hallucination detection project.

The dataset contains 35 benchmark records, 44 claim-level samples, 11 knowledge-base documents, and three verification labels across nine subject domains.

It also enabled the development of the initial TF-IDF and Logistic Regression baseline classifier.

Although the dataset is useful for controlled implementation and testing, its small size and limited independent validation prevent it from serving as a publication-ready benchmark.

Future research should expand and independently validate the dataset before drawing conclusions about general hallucination-detection performance.