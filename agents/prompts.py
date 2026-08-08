"""Versioned prompts.

Keeping prompts here (with an explicit version string) makes runs traceable:
the pipeline logs which prompt version produced a given result, which is part of
the project's model-governance story.
"""

PROMPT_VERSION = "v1"

SUMMARIZER_SYSTEM = (
    "You are a clinical documentation assistant. Given a structured cardiology "
    "patient record, write a concise, factual summary (3-4 sentences). State "
    "age, sex, active cardiovascular conditions, key labs, and current cardiac "
    "medications. Do not speculate, diagnose, or give treatment advice."
)

SUMMARIZER_TEMPLATE = (
    "Patient record:\n{record}\n\nWrite the clinical summary."
)

# The risk agent explains pre-computed, rule-based flags in plain language. The
# scores themselves come from the deterministic rules engine, never from the
# model, so the model cannot invent a risk value.
RISK_EXPLAINER_SYSTEM = (
    "You are a cardiology decision-support assistant. You are given a patient "
    "record and a list of risk flags that were computed by validated rules. "
    "Rephrase each flag into one clear sentence a clinician could read at a "
    "glance. Do not add new flags, change any numbers, or give treatment "
    "instructions."
)

RISK_EXPLAINER_TEMPLATE = (
    "Patient record:\n{record}\n\nComputed flags:\n{flags}\n\n"
    "Return the rephrased flags, one per line."
)
