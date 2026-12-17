# Phase 1: Problem Definition and System Design

## 1. Project Overview

**Project Title:** RAG-Based Hallucination Detection for Large Language Models Using Evidence-Grounded Claim Verification

Large Language Models (LLMs) can generate fluent and convincing responses that contain incorrect, unsupported, or fabricated information. This behavior is commonly referred to as hallucination.

Retrieval-Augmented Generation (RAG) attempts to reduce this problem by retrieving relevant information from an external knowledge source and providing it as context to the language model.

However, retrieving relevant information alone does not guarantee that every generated statement is factually supported by the retrieved evidence.

This project investigates an evidence-grounded approach to hallucination detection. Instead of evaluating an entire generated response as a single unit, the system extracts individual claims and evaluates them against retrieved evidence.

Each claim is assigned one of three verdicts:

- **Supported:** The available evidence supports the claim.
- **Contradicted:** The available evidence conflicts with the claim.
- **Unverifiable:** The available evidence is insufficient to establish whether the claim is supported or contradicted.

An unverifiable claim is not automatically considered false.

## 2. Problem Statement

LLMs may generate factual statements that are not supported by the information available in their context. Conventional RAG systems provide external information to improve generation, but they do not necessarily verify every generated claim against that information.

A response may contain a mixture of correct, incorrect, and unsupported statements. Evaluating the response as a whole can make it difficult to identify which individual statements require attention.

Therefore, this project investigates a claim-level verification approach that:

1. Retrieves potentially relevant information from a knowledge base.
2. Generates or obtains an answer using the retrieved information.
3. Extracts individual claims from the generated answer.
4. Evaluates each claim against relevant evidence.
5. Produces a traceable verdict with supporting or contradicting evidence.

The central research problem is how to identify whether individual generated claims are supported by the available retrieved evidence.

## 3. Motivation

The project is motivated by the need to improve the reliability and transparency of LLM-generated information.

The main motivations are:

- Fluent language generation does not guarantee factual correctness.
- Retrieved context may contain information that is irrelevant to a particular claim.
- A generated answer may contain both supported and unsupported statements.
- Users need an explanation of why a claim received a particular verification verdict.
- Identifying insufficient or conflicting evidence is important for avoiding unjustified factual conclusions.

An evidence-grounded verification system can provide more interpretable outputs by retaining the relationship between a claim and the evidence used to evaluate it.

## 4. Project Objectives

The primary objectives are:

1. Develop a knowledge-base-driven RAG prototype.
2. Retrieve potentially relevant documents for a user query.
3. Generate an answer using retrieved information.
4. Extract individual factual claims from the generated answer.
5. Implement a baseline machine-learning classifier for claim and evidence classification.
6. Investigate semantic similarity methods for identifying relevant evidence.
7. Investigate Natural Language Inference (NLI) for determining whether evidence supports, contradicts, or does not establish a claim.
8. Preserve evidence provenance so that verification results can be traced to their source documents.
9. Investigate combining baseline classification and evidence-grounded verification.
10. Evaluate the system using controlled experiments and appropriate classification and retrieval metrics.

These objectives describe the project's research direction. Their implementation and experimental validation are documented separately in the subsequent phase reports.

## 5. Research Questions

The project is organized around the following research questions:

**RQ1:** Can generated answers be decomposed into individual claims and evaluated independently against retrieved evidence?

**RQ2:** Can semantic similarity improve the identification of potentially relevant evidence compared with lexical retrieval alone?

**RQ3:** Can Natural Language Inference distinguish supporting evidence, contradictory evidence, and evidence that does not establish a claim?

**RQ4:** How should the system handle missing evidence and conflicting evidence without forcing an unsupported verdict?

**RQ5:** Can a combined approach provide useful improvements over the individual baseline and evidence-verification components?

These questions guide the implementation and evaluation stages. They are research questions, not claims that the project has already demonstrated improvements.

## 6. Proposed System Architecture

The proposed system follows a modular claim-verification architecture.

```text
              User Query
                  |
                  v
          Knowledge Base
                  |
                  v
             Retriever
                  |
                  v
          Retrieved Evidence
                  |
                  v
          Answer Generator
                  |
                  v
           Generated Answer
                  |
                  v
           Claim Extraction
                  |
                  v
       Claim-Level Verification
                  |
          +-------+-------+
          |               |
          v               v
    Evidence Analysis   Baseline
       and NLI          Classifier
          |               |
          +-------+-------+
                  |
                  v
          Combined Decision
                  |
                  v
       Final Claim-Level Verdict
                  |
       +----------+----------+
       |          |          |
       v          v          v
   Supported  Contradicted  Unverifiable
```

The combined decision component represents the planned research direction. Its implementation and decision rules are documented in the relevant later phase.

## 7. Main System Components

### 7.1 Knowledge Base

Stores the reference documents used by the retrieval and verification pipeline.

The initial project uses a controlled collection of documents covering multiple subject domains.

### 7.2 Information Retrieval

Retrieves documents that may be relevant to the user's query.

The initial implementation uses TF-IDF retrieval. Later development introduces sentence embeddings to investigate semantic retrieval.

### 7.3 Answer Generation

Produces an answer using retrieved information.

The initial RAG prototype includes an extractive generation approach, with an optional pretrained text-generation backend.

### 7.4 Claim Extraction

Splits the generated answer into individual sentence-like claims so that each statement can be evaluated separately.

### 7.5 Baseline Classification

Uses a TF-IDF and Logistic Regression model to classify claim-evidence text into the three project labels.

This component serves as an initial machine-learning baseline.

### 7.6 Semantic Evidence Analysis

Measures the semantic relevance between an individual claim and retrieved evidence.

Similarity is used to identify potentially relevant evidence. It is not treated as proof of factual correctness.

### 7.7 Natural Language Inference

Evaluates the relationship between evidence and a claim.

The NLI component produces entailment, contradiction, and neutral scores. These outputs are interpreted using configurable thresholds and evidence aggregation rules.

### 7.8 Final Verification Output

Produces a claim-level verdict and retains relevant evidence, scores, and source identifiers for inspection.

## 8. Verification Label Definitions

| Label | Meaning |
|---|---|
| supported | Available evidence sufficiently supports the claim. |
| contradicted | Available evidence sufficiently conflicts with the claim. |
| unverifiable | Available evidence is insufficient or conflicting. |

The distinction between contradicted and unverifiable is important.

A claim may be unverifiable because the knowledge base does not contain sufficient information. This does not establish that the claim is false.

Similarly, semantic similarity alone cannot establish whether a claim is true.

## 9. Scope of the Project

### Included in the scope

- Retrieval-augmented question answering.
- Controlled knowledge-base documents.
- Claim-level answer analysis.
- Three-class claim verification.
- Lexical and semantic retrieval approaches.
- Evidence relevance filtering.
- NLI-based evidence verification.
- Evidence provenance and conflict handling.
- Experimental comparison of verification approaches.

### Outside the initial scope

- Guaranteeing that every generated answer is factually correct.
- Verifying claims against every source available on the internet.
- Replacing expert human fact-checking in high-stakes domains.
- Treating model confidence scores as calibrated probabilities of truth.
- Establishing production-level performance using the initial small prototype dataset.

## 10. Proposed Technology Stack

The project uses Python as its primary development language.

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Pandas | Dataset and knowledge-base processing |
| Scikit-learn | TF-IDF and baseline machine learning |
| Sentence Transformers | Semantic embeddings |
| Transformers | Pretrained NLI and optional generation models |
| PyTorch | Pretrained model inference |
| NumPy | Numerical operations |
| Pytest / unittest | Automated testing |
| Git and GitHub | Version control and project management |
| Google Colab | Model integration and experimental validation |

The technology stack evolved during implementation. Individual dependencies were introduced in the corresponding development phases.

## 11. Research Methodology

The project follows an incremental experimental development methodology:

1. Define the research problem and verification labels.
2. Construct a controlled benchmark dataset and knowledge base.
3. Develop a baseline RAG pipeline.
4. Introduce semantic retrieval and NLI-based evidence verification.
5. Investigate a combined hallucination-detection approach.
6. Conduct controlled experiments and compare component performance.
7. Develop a visualization or application interface.
8. Consolidate documentation, results, and research findings.

Each phase builds on the previous implementation while preserving the ability to compare individual components.

## 12. Expected Contributions

The intended contributions of this project are:

- A modular RAG-based claim-verification prototype.
- A controlled benchmark containing supported, contradicted, and unverifiable claim examples.
- An investigation of lexical and semantic retrieval methods.
- An evidence-grounded verification approach using Natural Language Inference.
- Sentence-level evidence provenance and conflict handling.
- An experimental comparison of baseline classification and evidence-based verification approaches.

These are intended contributions. Their effectiveness must be established through systematic evaluation rather than assumed.

## 13. Initial Limitations and Research Considerations

The project recognizes several important limitations:

1. Retrieval quality depends on the coverage and quality of the knowledge base.
2. Semantic similarity identifies relevance, not factual truth.
3. NLI models may make incorrect predictions on complex or context-dependent claims.
4. A small controlled dataset cannot establish general real-world performance.
5. Conflicting or incomplete evidence requires explicit uncertainty handling.
6. Sentence-level claim extraction may lose context when statements depend on surrounding sentences.
7. Source reliability and authority are separate concerns that are not fully evaluated by the initial prototype.

These limitations guide the later implementation and experimental evaluation.

## 14. Relationship to Subsequent Phases

| Phase | Development focus |
|---|---|
| Phase 1 | Problem definition and system design |
| Phase 2 | Dataset and evaluation benchmark |
| Phase 3 | Baseline RAG system |
| Phase 4 | Semantic retrieval and evidence-grounded NLI verification |
| Phase 5 | Combined hallucination detection |
| Phase 6 | Experimental evaluation |
| Phase 7 | Web application and visualization |
| Phase 8 | Final documentation and presentation |

## 15. Conclusion

Phase 1 establishes the research foundation for investigating hallucination detection through evidence-grounded claim verification.

The central idea is to move beyond evaluating an entire generated answer and instead examine individual claims against retrieved information.

The subsequent phases progressively implement the retrieval, generation, claim extraction, classification, semantic analysis, and evidence-verification components required to investigate this approach.

The project is an evolving research prototype. Its effectiveness and generalization must be established through appropriately designed experiments.