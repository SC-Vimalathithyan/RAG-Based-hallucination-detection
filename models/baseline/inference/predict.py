import pickle
import sys
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "hallucination_detector.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

claim = input("Enter claim: ").strip()
evidence = input("Enter evidence: ").strip()

text = claim + " [EVIDENCE] " + evidence
label = model.predict([text])[0]
prob = model.predict_proba([text])[0]
classes = model.named_steps["clf"].classes_

print("\nPrediction:", label)
print("Confidence:", round(float(max(prob)), 4))
print("\nClass probabilities:")
for cls, p in sorted(zip(classes, prob), key=lambda x: -x[1]):
    print(f"  {cls}: {p:.4f}")
