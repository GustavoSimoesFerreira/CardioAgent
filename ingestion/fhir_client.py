"""Cohort ingestion over HTTP.

Resolution order:
  1. Live FHIR API (HAPI / mock.health) if it returns cardiology patients.
  2. Hosted dataset URL (a fixed pre-generated cohort) if configured. The hosted
     dataset may be either a FHIR Bundle or a plain array of normalized patients.
  3. Bundled sample cohort shipped in the repo.

Everything comes over the network or from a committed JSON file -- nothing is
generated locally. The normalized output is always a list[Patient].
"""
from __future__ import annotations

import json
import os

import requests

from config import SETTINGS
from models import Patient

_SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sample_cohort.json")

# SNOMED / display fragments we treat as cardiovascular, mapped to our labels.
_CONDITION_MAP = {
    "atrial fibrillation": "atrial fibrillation",
    "heart failure": "heart failure",
    "congestive": "heart failure",
    "coronary": "coronary artery disease",
    "myocardial infarction": "myocardial infarction",
    "hypertension": "hypertension",
    "diabetes": "type 2 diabetes",
    "peripheral artery": "peripheral artery disease",
}

# LOINC codes for the observations we care about.
_LDL_LOINC = {"18262-6", "13457-7", "2089-1"}
_SBP_LOINC = {"8480-6"}
_DBP_LOINC = {"8462-4"}


def load_cohort(prefer_live: bool = True) -> tuple[list[Patient], str]:
    """Return (patients, source_label)."""
    if prefer_live and SETTINGS.fhir_base_url:
        try:
            patients = _from_fhir(SETTINGS.fhir_base_url, SETTINGS.max_patients)
            if patients:
                return patients, f"FHIR API ({SETTINGS.fhir_base_url})"
        except Exception:
            pass  # fall through to hosted / bundled

    if SETTINGS.hosted_dataset_url:
        try:
            patients = _from_hosted(SETTINGS.hosted_dataset_url)
            if patients:
                return patients, "hosted dataset"
        except Exception:
            pass

    return _from_bundled(), "bundled sample cohort"


# --- sources -----------------------------------------------------------------
def _from_bundled() -> list[Patient]:
    with open(_SAMPLE_PATH, encoding="utf-8") as fh:
        return [Patient.from_dict(d) for d in json.load(fh)]


def _from_hosted(url: str) -> list[Patient]:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    # A hosted dataset can be a FHIR Bundle or a plain normalized array.
    if isinstance(data, dict) and data.get("resourceType") == "Bundle":
        return _patients_from_bundle(data)
    return [Patient.from_dict(d) for d in data]


def _from_fhir(base_url: str, limit: int) -> list[Patient]:
    """Query a FHIR R4 server and normalize into Patient objects.

    Kept intentionally simple: pulls a page of Patients, then their Conditions,
    Observations and MedicationRequests. Public test servers are noisy and may
    not be cardiology-rich, which is exactly why the hosted/bundled fallbacks
    exist.
    """
    patients: list[Patient] = []
    bundle = _get(f"{base_url}/Patient", params={"_count": limit})
    for entry in bundle.get("entry", [])[:limit]:
        res = entry.get("resource", {})
        pid = res.get("id")
        if not pid:
            continue
        patient = Patient(
            id=pid,
            age=_age_from_birthdate(res.get("birthDate")),
            sex=(res.get("gender") or "unknown"),
        )
        for e in _get(f"{base_url}/Condition",
                      params={"subject": f"Patient/{pid}", "_count": 50}).get("entry", []):
            _apply_condition(patient, e.get("resource", {}))
        for e in _get(f"{base_url}/Observation",
                      params={"subject": f"Patient/{pid}", "_count": 100}).get("entry", []):
            _apply_observation(patient, e.get("resource", {}))
        for e in _get(f"{base_url}/MedicationRequest",
                      params={"subject": f"Patient/{pid}", "_count": 50}).get("entry", []):
            _apply_medication(patient, e.get("resource", {}))
        patients.append(patient)
    # Keep only cardiology-relevant patients; if none qualify, return empty so
    # load_cohort() falls through to the hosted / bundled cohort.
    return [p for p in patients if p.conditions]


# --- FHIR Bundle parsing (shared by hosted datasets) -------------------------
def _patients_from_bundle(bundle: dict) -> list[Patient]:
    """Normalize a FHIR collection Bundle into Patient objects."""
    patients: dict[str, Patient] = {}
    deferred: list[dict] = []  # non-Patient resources, applied in a second pass

    for entry in bundle.get("entry", []):
        res = entry.get("resource", {})
        rtype = res.get("resourceType")
        if rtype == "Patient":
            pid = res.get("id")
            if pid:
                patients[pid] = Patient(
                    id=pid,
                    age=_age_from_birthdate(res.get("birthDate")),
                    sex=(res.get("gender") or "unknown"),
                )
        else:
            deferred.append(res)

    for res in deferred:
        pid = _subject_id(res)
        patient = patients.get(pid)
        if patient is None:
            continue
        rtype = res.get("resourceType")
        if rtype == "Condition":
            _apply_condition(patient, res)
        elif rtype == "Observation":
            _apply_observation(patient, res)
        elif rtype == "MedicationRequest":
            _apply_medication(patient, res)

    return list(patients.values())


def _subject_id(res: dict) -> str:
    ref = res.get("subject", {}).get("reference", "")
    return ref.split("/", 1)[1] if "/" in ref else ref


# --- resource-level normalizers (shared by live + bundle paths) --------------
def _apply_condition(patient: Patient, res: dict) -> None:
    text = _coding_text(res.get("code", {})).lower()
    for fragment, label in _CONDITION_MAP.items():
        if fragment in text and label not in patient.conditions:
            patient.conditions.append(label)


def _apply_observation(patient: Patient, res: dict) -> None:
    codes = {c.get("code") for c in res.get("code", {}).get("coding", [])}
    value = res.get("valueQuantity", {}).get("value")
    if value is None:
        # blood pressure may be a component-style observation
        for comp in res.get("component", []):
            comp_codes = {c.get("code") for c in comp.get("code", {}).get("coding", [])}
            cval = comp.get("valueQuantity", {}).get("value")
            if comp_codes & _SBP_LOINC and cval is not None:
                patient.sbp_mm_hg = float(cval)
            if comp_codes & _DBP_LOINC and cval is not None:
                patient.dbp_mm_hg = float(cval)
        return
    if codes & _LDL_LOINC:
        patient.ldl_mg_dl = float(value)
    elif codes & _SBP_LOINC:
        patient.sbp_mm_hg = float(value)
    elif codes & _DBP_LOINC:
        patient.dbp_mm_hg = float(value)


def _apply_medication(patient: Patient, res: dict) -> None:
    text = _coding_text(res.get("medicationCodeableConcept", {}))
    if text:
        patient.medications.append(text.lower())


# --- low-level helpers -------------------------------------------------------
def _get(url: str, params: dict | None = None) -> dict:
    resp = requests.get(url, params=params, headers={"Accept": "application/fhir+json"}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _age_from_birthdate(birth: str | None) -> int:
    if not birth:
        return 0
    try:
        from datetime import date
        y, m, d = (int(x) for x in birth.split("-")[:3])
        today = date.today()
        return today.year - y - ((today.month, today.day) < (m, d))
    except Exception:
        return 0


def _coding_text(concept: dict) -> str:
    if concept.get("text"):
        return concept["text"]
    for coding in concept.get("coding", []):
        if coding.get("display"):
            return coding["display"]
    return ""