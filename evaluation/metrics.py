"""Evaluation layer.

The deterministic rules engine is the ground truth. This module re-runs the
rules over the same cohort and checks that every flag surfaced in the pipeline
results matches, producing agreement metrics and a confusion matrix per flag
type. Because the risk agent only rephrases rule output (never invents scores),
100% agreement is expected -- the point is to *demonstrate* the governance
harness, so any drift (e.g. a future model-based flagger) would be caught.
"""
from __future__ import annotations

from agents import risk_rules
from ingestion.fhir_client import load_cohort
from models import Patient


def _rule_flag_names(patient: Patient) -> set[str]:
    return {f.name for f in risk_rules.evaluate(patient)}


def evaluate_results(payload: dict) -> dict:
    """Return agreement metrics comparing payload flags to fresh rule output."""
    cohort, _ = load_cohort(prefer_live=False)  # deterministic bundled/hosted set
    by_id = {p.id: p for p in cohort}

    tp = fp = fn = 0
    per_flag: dict[str, dict[str, int]] = {}

    for result in payload.get("results", []):
        pid = result["patient"]["id"]
        patient = by_id.get(pid)
        if patient is None:
            patient = Patient.from_dict(result["patient"])
        expected = _rule_flag_names(patient)
        produced = {f["name"] for f in result.get("flags", [])}

        for name in expected | produced:
            bucket = per_flag.setdefault(name, {"tp": 0, "fp": 0, "fn": 0})
            if name in expected and name in produced:
                tp += 1
                bucket["tp"] += 1
            elif name in produced:  # produced but not expected
                fp += 1
                bucket["fp"] += 1
            else:  # expected but missing
                fn += 1
                bucket["fn"] += 1

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "confusion": {"tp": tp, "fp": fp, "fn": fn},
        "per_flag": per_flag,
    }


if __name__ == "__main__":
    import json
    import os

    path = os.path.join(os.path.dirname(__file__), "..", "data", "results.json")
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    print(json.dumps(evaluate_results(payload), indent=2))
