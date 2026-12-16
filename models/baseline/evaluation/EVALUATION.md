# Baseline Hallucination Detector

Model: TF-IDF + Logistic Regression

Training claims: 30
Validation claims: 7
Test claims: 7
Validation accuracy: 0.2857
Test accuracy: 0.1429

This model was trained only on the prototype dataset created for this project.
Because the dataset is very small, the reported score should NOT be treated
as evidence of general real-world hallucination-detection performance.

The model expects two inputs:
1. Claim
2. Evidence

It predicts one of:
- supported
- contradicted
- unverifiable
