"""Pipeline orchestration.

For each patient: run the deterministic rules, summarize the record, rephrase
the flags, and ground each flag in a guideline via RAG. Writes results.json,
which the dashboard loads for an instant first paint.

Kept as a plain, readable function for the initial version; it can be wrapped
in a LangGraph graph later without changing the per-patient steps.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from agents import agents, prompts, risk_rules
from agents.openrouter_client import OpenRouterClient
from config import SETTINGS
from ingestion.fhir_client import load_cohort
from models import PatientResult
from rag.retriever import GuidelineRetriever

_RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "results.json")


def run(prefer_live: bool = True, write: bool = True) -> dict:
    client = OpenRouterClient()
    retriever = GuidelineRetriever(client)
    patients, source = load_cohort(prefer_live=prefer_live)

    results: list[PatientResult] = []
    for patient in patients:
        flags = risk_rules.evaluate(patient)
        # Ground each flag in a guideline excerpt. Query by flag NAME only (a
        # small fixed set) — not the patient-specific detail — so the retriever's
        # per-text embedding cache actually hits across the cohort.
        for flag in flags:
            match = retriever.best_match(flag.name)
            if match:
                flag.guideline = match.id
        flags = agents.explain_flags(patient, flags, client)
        summary = agents.summarize(patient, client)
        results.append(PatientResult(patient=patient, summary=summary, flags=flags))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompt_version": prompts.PROMPT_VERSION,
        "source": source,
        "mode": "live-llm" if client.available else "offline-deterministic",
        "reasoning_model": SETTINGS.reasoning_model if client.available else None,
        "patient_count": len(results),
        "results": [r.to_dict() for r in results],
    }

    if write:
        with open(_RESULTS_PATH, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    return payload


if __name__ == "__main__":
    out = run()
    print(f"Processed {out['patient_count']} patients "
          f"from {out['source']} in {out['mode']} mode.")
    print(f"Wrote {_RESULTS_PATH}")