# Phase 3: Baseline RAG Pipeline

## Objective and architecture

This phase connects the existing knowledge base to a first retrieval-augmented
answering and claim-verification flow:

```text
Question -> TF-IDF retriever -> retrieved evidence -> answer generator
         -> sentence-based claim extraction -> existing baseline verifier
```

The code is split into independently usable components under `src/rag/`.

## Dependencies

The default Phase 3 pipeline uses the core dependencies `pandas` and
`scikit-learn`, supplied through `requirements.txt` and included by
`requirements-phase3.txt`. Install them from the project root with:

```powershell
pip install -r requirements-phase3.txt
```

The optional FLAN-T5 backend requires `transformers`, `torch`, and
`sentencepiece`. These are not installed by the default requirements file;
install them only when using that backend:

```powershell
pip install transformers torch sentencepiece
```

## Retriever methodology

`TfidfRetriever` loads `data/processed/knowledge_base.csv` with pandas, fits a
TF-IDF vectorizer over the document text, and ranks query matches with cosine
similarity. Only documents with positive lexical similarity are returned.
This TF-IDF retrieval method is a baseline and does not understand semantic
similarity or synonyms.

## Generator methodology

The default `ExtractiveGenerator` returns retrieved text verbatim and adds no
new facts. It is the safe baseline, though it may return several snippets
rather than a concise synthesized answer. Optional `FlanT5Generator` uses
`google/flan-t5-small`; it imports `transformers`, `torch`, and `sentencepiece`
only when selected. Those packages are not mandatory for the basic pipeline.

## Claim extraction and verification

The claim extractor splits an answer into sentence-like statements using
punctuation and line breaks. The verifier loads the existing
`models/baseline/hallucination_detector.pkl` by a path derived from its own
source file. It passes each claim and the configured evidence as
`claim + " [EVIDENCE] " + evidence`, matching the baseline model's input format.

For this Phase 3 baseline, `verification_evidence` can be `top_1` or
`combined`. The default is `top_1`. This simple policy is not claimed to be the
optimal verification strategy. An `unverifiable` label means only that the
provided evidence did not establish the claim; it is not proof of a
hallucination. The CLI calls such results “potentially unsupported” where
appropriate.

## Run the system

From the project root, with the project dependencies available to `python`:

```powershell
python src/rag/run_rag.py
```

The application reads `configs/rag_config.json`, prompts for a question, and
prints retrieved evidence, the generated answer, claim analyses, confidence,
probabilities, and summary counts.

## Run tests

From the project root:

```powershell
python -m unittest discover -s tests -v
```

The retriever, generator, and claim extractor tests run independently. The
verifier test loads and exercises the existing serialized model.

## Limitations and next phase

- TF-IDF retrieval is a lexical baseline.
- The existing classifier is a baseline hallucination detector trained on a
  small, controlled dataset; its evaluation results are weak and it is not a
  production-quality detector.
- The serialized classifier records scikit-learn 1.8.0; `requirements.txt`
  pins that version. A runtime using another scikit-learn version may emit
  pickle compatibility warnings. In this development environment, Windows
  Application Control blocks a SciPy extension when importing from `.venv`,
  so CLI validation used the machine's scikit-learn 1.9.1 runtime and emitted
  the corresponding version warning.
- Sentence splitting is deliberately simple and can mishandle abbreviations
  or compound claims.
- Extractive output can be repetitive, and the verifier's single-evidence
  strategy can miss relevant support elsewhere in the retrieved set.
- Semantic embedding retrieval, more robust claim extraction, and stronger
  verification methods such as NLI can be explored in a later phase.

The system is a research prototype, not a production-ready hallucination
detection system.
