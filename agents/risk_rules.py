"""Transparent, deterministic cardiology risk rules.

These interpretable scores are the backbone of the project: the risk agent uses
them so every flag is traceable, and the evaluation layer uses them as the
ground-truth labels the LLM output is checked against.

NOTE: these are simplified educational implementations, not validated clinical
calculators. In particular the 10-year risk heuristic is NOT the ACC/AHA Pooled
Cohort Equations. Do not use for clinical decisions.
"""
from __future__ import annotations

from models import Patient, RiskFlag

# Condition label helpers -----------------------------------------------------
_HF = {"heart failure", "congestive heart failure"}
_HTN = {"hypertension", "essential hypertension"}
_DM = {"diabetes", "diabetes mellitus", "type 2 diabetes"}
_STROKE = {"stroke", "transient ischemic attack", "tia", "thromboembolism"}
_VASCULAR = {"myocardial infarction", "coronary artery disease",
             "peripheral artery disease", "peripheral vascular disease"}
_AFIB = {"atrial fibrillation"}


def _has(patient: Patient, labels: set[str]) -> bool:
    return any(c.strip().lower() in labels for c in patient.conditions)


# CHA2DS2-VASc ----------------------------------------------------------------
def cha2ds2_vasc(patient: Patient) -> int:
    """Stroke-risk score for atrial fibrillation patients (0-9)."""
    score = 0
    if _has(patient, _HF):
        score += 1
    if _has(patient, _HTN):
        score += 1
    if patient.age >= 75:
        score += 2
    elif patient.age >= 65:
        score += 1
    if _has(patient, _DM):
        score += 1
    if _has(patient, _STROKE):
        score += 2
    if _has(patient, _VASCULAR):
        score += 1
    if patient.sex.lower() == "female":
        score += 1
    return score


def simplified_10yr_risk(patient: Patient) -> float:
    """A rough, illustrative 10-year cardiovascular risk heuristic (%).

    This is deliberately simple and is NOT the validated Pooled Cohort
    Equations. It exists only to give the dashboard a continuous risk axis.
    """
    risk = max(0.0, (patient.age - 40) * 0.6)
    if patient.sex.lower() == "male":
        risk += 3
    if _has(patient, _DM):
        risk += 5
    if _has(patient, _HTN):
        risk += 4
    if _has(patient, _VASCULAR):
        risk += 8
    if patient.sbp_mm_hg and patient.sbp_mm_hg >= 140:
        risk += 3
    if patient.ldl_mg_dl and patient.ldl_mg_dl >= 130:
        risk += 3
    return round(min(risk, 95.0), 1)


def evaluate(patient: Patient) -> list[RiskFlag]:
    """Run all rules and return the flags that fire for this patient."""
    flags: list[RiskFlag] = []
    high_risk = _has(patient, _VASCULAR) or _has(patient, _DM)

    # Stroke risk in atrial fibrillation
    if _has(patient, _AFIB):
        score = cha2ds2_vasc(patient)
        if score >= 2:
            flags.append(RiskFlag(
                name="Elevated stroke risk (CHA2DS2-VASc)",
                severity="high",
                score=float(score),
                detail=(f"CHA2DS2-VASc = {score} in a patient with atrial "
                        "fibrillation; anticoagulation is typically considered."),
            ))

    # LDL vs. target
    if patient.ldl_mg_dl is not None:
        target = 70 if high_risk else 100
        if patient.ldl_mg_dl > target:
            flags.append(RiskFlag(
                name="LDL above target",
                severity="warning",
                score=patient.ldl_mg_dl,
                detail=(f"LDL {patient.ldl_mg_dl:.0f} mg/dL exceeds the "
                        f"{target} mg/dL target for this risk category."),
            ))

    # Uncontrolled blood pressure
    if (patient.sbp_mm_hg and patient.sbp_mm_hg >= 140) or \
       (patient.dbp_mm_hg and patient.dbp_mm_hg >= 90):
        flags.append(RiskFlag(
            name="Uncontrolled blood pressure",
            severity="warning",
            detail=(f"BP {patient.sbp_mm_hg:.0f}/{patient.dbp_mm_hg:.0f} mm Hg "
                    "is above the 140/90 threshold."),
        ))

    # Simple drug-drug interaction: anticoagulant + antiplatelet
    meds = {m.strip().lower() for m in patient.medications}
    anticoag = {"warfarin", "apixaban", "rivaroxaban", "dabigatran"}
    antiplatelet = {"aspirin", "clopidogrel", "ticagrelor"}
    if meds & anticoag and meds & antiplatelet:
        flags.append(RiskFlag(
            name="Bleeding risk: anticoagulant + antiplatelet",
            severity="high",
            detail="Concurrent anticoagulant and antiplatelet therapy raises "
                   "bleeding risk and warrants review.",
        ))

    return flags
