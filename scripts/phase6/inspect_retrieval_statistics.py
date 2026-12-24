
import json
from pathlib import Path

report_path = (
    Path("results")
    / "phase6"
    / "4_6"
    / "statistics"
    / "paired_statistical_analysis.json"
)

with report_path.open("r", encoding="utf-8") as file:
    report = json.load(file)

print("CLAIMS:", report["claim_count"])

print("\nOVERALL RESULTS")

for metric, result in report["overall"]["metrics"].items():
    difference = result.get(
        "mean_difference",
        result.get("success_rate_difference"),
    )

    p_value = result.get(
        "permutation", {}
    ).get(
        "p_value",
        result.get("p_value"),
    )

    adjusted_p = report[
        "overall"
    ]["holm_adjusted_p_values"][metric]

    confidence_interval = result.get(
        "bootstrap", {}
    ).get(
        "confidence_interval",
        "N/A",
    )

    print(f"\n{metric}")
    print(f"  Difference: {difference}")
    print(f"  Raw p-value: {p_value}")
    print(f"  Holm-adjusted p-value: {adjusted_p}")
    print(f"  95% CI: {confidence_interval}")

print("\nLATENCY")

latency = report["latency"]["overall"]

print("TF-IDF mean:", latency["baseline_mean"])
print("Embedding mean:", latency["candidate_mean"])
print("Difference:", latency["mean_difference"])
print("95% CI:", latency["bootstrap"]["confidence_interval"])
print(
    "Permutation p-value:",
    latency["permutation"]["p_value"],
)
