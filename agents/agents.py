"""The LLM-facing agents: summarizer and risk explainer.

Both degrade gracefully: without an OpenRouter key they produce deterministic
template output so the pipeline still runs end to end.
"""
from __future__ import annotations

from agents import prompts
from agents.openrouter_client import OpenRouterClient
from config import SETTINGS
from models import Patient, RiskFlag


def _record_text(patient: Patient) -> str:
    parts = [
        f"id={patient.id}",
        f"age={patient.age}",
        f"sex={patient.sex}",
        f"conditions={', '.join(patient.conditions) or 'none recorded'}",
        f"medications={', '.join(patient.medications) or 'none recorded'}",
    ]
    if patient.ldl_mg_dl is not None:
        parts.append(f"LDL={patient.ldl_mg_dl:.0f} mg/dL")
    if patient.sbp_mm_hg and patient.dbp_mm_hg:
        parts.append(f"BP={patient.sbp_mm_hg:.0f}/{patient.dbp_mm_hg:.0f} mm Hg")
    return "; ".join(parts)


def summarize(patient: Patient, client: OpenRouterClient) -> str:
    record = _record_text(patient)
    if not client.available:
        return _template_summary(patient)
    return client.chat(
        prompt=prompts.SUMMARIZER_TEMPLATE.format(record=record),
        model=SETTINGS.reasoning_model,
        system=prompts.SUMMARIZER_SYSTEM,
    )


def explain_flags(patient: Patient, flags: list[RiskFlag], client: OpenRouterClient) -> list[RiskFlag]:
    """Optionally rephrase rule-based flags. Numbers/severities are unchanged."""
    if not client.available or not flags:
        return flags
    record = _record_text(patient)
    flag_lines = "\n".join(f"- {f.name}: {f.detail}" for f in flags)
    try:
        rephrased = client.chat(
            prompt=prompts.RISK_EXPLAINER_TEMPLATE.format(record=record, flags=flag_lines),
            model=SETTINGS.reasoning_model,
            system=prompts.RISK_EXPLAINER_SYSTEM,
        )
        lines = [ln.strip("-• ").strip() for ln in rephrased.splitlines() if ln.strip()]
        for flag, line in zip(flags, lines):
            if line:
                flag.detail = line
    except Exception:
        # Never let a model failure drop the deterministic flags.
        pass
    return flags


def _template_summary(patient: Patient) -> str:
    conds = ", ".join(patient.conditions) or "no recorded cardiovascular conditions"
    meds = ", ".join(patient.medications) or "no recorded cardiac medications"
    labs = []
    if patient.ldl_mg_dl is not None:
        labs.append(f"LDL {patient.ldl_mg_dl:.0f} mg/dL")
    if patient.sbp_mm_hg and patient.dbp_mm_hg:
        labs.append(f"BP {patient.sbp_mm_hg:.0f}/{patient.dbp_mm_hg:.0f} mm Hg")
    lab_text = ("; ".join(labs)) if labs else "no key labs recorded"
    return (f"{patient.age}-year-old {patient.sex} with {conds}. "
            f"Key results: {lab_text}. Current medications: {meds}.")
