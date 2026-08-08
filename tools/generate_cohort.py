"""Generate a fixed synthetic cardiology cohort as a FHIR Bundle.

This is the hybrid dataset-of-record for the project: it produces a
deterministic (seeded) cohort of 100 cardiovascular patients and writes them as
a single FHIR R4 collection Bundle. Upload the output as a GitHub release asset
and point HOSTED_DATASET_URL at its raw URL.

- Deterministic: the same seed always yields the same cohort (reproducible).
- FHIR-shaped: Patient / Condition / Observation / MedicationRequest resources,
  so it round-trips through the same normalization the live FHIR path uses.
- No network and no third-party deps: standard library only.

Run:  python -m tools.generate_cohort --patients 100 --seed 42 --out data/cohort_fhir.json

NOTE: synthetic, educational data only. Not real patients, not Synthea output.
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date

# Reference date used to derive birthDate from age. The loader recomputes age
# from birthDate against the real current date, so age may drift by up to ~1
# year over time; this only matters at the 65/75 CHA2DS2-VASc thresholds.
_REFERENCE_DATE = date(2026, 1, 1)

# LOINC codes matching the ingestion parser.
_LDL_LOINC = "18262-6"
_SBP_LOINC = "8480-6"
_DBP_LOINC = "8462-4"

# Condition catalog: (display text, probability). Display text must contain the
# substrings the ingestion CONDITION_MAP looks for.
_CONDITIONS = [
    ("Essential hypertension", 0.62),
    ("Type 2 diabetes mellitus", 0.32),
    ("Atrial fibrillation", 0.26),
    ("Coronary artery disease", 0.30),
    ("Old myocardial infarction", 0.15),
    ("Congestive heart failure", 0.20),
    ("Peripheral artery disease", 0.10),
]


def _pick_conditions(rng: random.Random) -> list[str]:
    chosen = [name for name, p in _CONDITIONS if rng.random() < p]
    # Keep the cohort cardiology-flavored: most patients have >=1 CV condition,
    # but leave a few "controls" with none.
    if not chosen and rng.random() < 0.85:
        chosen = [rng.choice([c[0] for c in _CONDITIONS])]
    return chosen


def _pick_medications(rng: random.Random, conditions: list[str]) -> list[str]:
    conds = " ".join(conditions).lower()
    meds: list[str] = []
    if "diabetes" in conds:
        meds.append("Metformin")
    if "hypertension" in conds:
        meds.append(rng.choice(["Lisinopril", "Amlodipine", "Losartan"]))
    if "heart failure" in conds or "congestive" in conds:
        meds += ["Furosemide", rng.choice(["Carvedilol", "Bisoprolol"])]
    if "coronary" in conds or "myocardial" in conds:
        meds.append("Atorvastatin")
        meds.append(rng.choice(["Aspirin", "Clopidogrel"]))  # antiplatelet
    if "atrial fibrillation" in conds:
        meds.append(rng.choice(["Warfarin", "Apixaban", "Rivaroxaban"]))  # anticoagulant
    return list(dict.fromkeys(meds))  # de-dupe, keep order


def _pick_observations(rng: random.Random, conditions: list[str]) -> dict[str, float]:
    conds = " ".join(conditions).lower()
    dyslipidemic = "coronary" in conds or "myocardial" in conds or "diabetes" in conds
    ldl_center = 135 if dyslipidemic else 105
    ldl = max(50, round(rng.gauss(ldl_center, 25)))

    hypertensive = "hypertension" in conds
    sbp_center = 148 if hypertensive else 126
    sbp = max(95, round(rng.gauss(sbp_center, 14)))
    dbp = max(60, round(rng.gauss(sbp - 62, 6)))
    return {"ldl": float(ldl), "sbp": float(sbp), "dbp": float(dbp)}


def _birthdate(age: int) -> str:
    year = _REFERENCE_DATE.year - age
    return f"{year:04d}-{_REFERENCE_DATE.month:02d}-{_REFERENCE_DATE.day:02d}"


# --- FHIR resource builders --------------------------------------------------
def _patient_resource(pid: str, age: int, sex: str) -> dict:
    return {
        "resourceType": "Patient",
        "id": pid,
        "gender": sex,
        "birthDate": _birthdate(age),
    }


def _condition_resource(pid: str, idx: int, display: str) -> dict:
    return {
        "resourceType": "Condition",
        "id": f"{pid}-cond-{idx}",
        "subject": {"reference": f"Patient/{pid}"},
        "code": {"text": display, "coding": [{"display": display}]},
    }


def _observation_resource(pid: str, idx: int, loinc: str, display: str,
                          value: float, unit: str) -> dict:
    return {
        "resourceType": "Observation",
        "id": f"{pid}-obs-{idx}",
        "subject": {"reference": f"Patient/{pid}"},
        "code": {"coding": [{"system": "http://loinc.org", "code": loinc, "display": display}]},
        "valueQuantity": {"value": value, "unit": unit},
    }


def _medication_resource(pid: str, idx: int, name: str) -> dict:
    return {
        "resourceType": "MedicationRequest",
        "id": f"{pid}-med-{idx}",
        "subject": {"reference": f"Patient/{pid}"},
        "medicationCodeableConcept": {"text": name, "coding": [{"display": name}]},
    }


def build_bundle(n_patients: int, seed: int) -> dict:
    rng = random.Random(seed)
    entries: list[dict] = []

    for i in range(1, n_patients + 1):
        pid = f"cohort-{i:03d}"
        age = min(92, max(45, round(rng.gauss(68, 11))))
        sex = rng.choice(["male", "female"])
        conditions = _pick_conditions(rng)
        meds = _pick_medications(rng, conditions)
        obs = _pick_observations(rng, conditions)

        entries.append({"resource": _patient_resource(pid, age, sex)})
        for j, cond in enumerate(conditions):
            entries.append({"resource": _condition_resource(pid, j, cond)})
        entries.append({"resource": _observation_resource(
            pid, 0, _LDL_LOINC, "LDL cholesterol", obs["ldl"], "mg/dL")})
        entries.append({"resource": _observation_resource(
            pid, 1, _SBP_LOINC, "Systolic blood pressure", obs["sbp"], "mm[Hg]")})
        entries.append({"resource": _observation_resource(
            pid, 2, _DBP_LOINC, "Diastolic blood pressure", obs["dbp"], "mm[Hg]")})
        for j, med in enumerate(meds):
            entries.append({"resource": _medication_resource(pid, j, med)})

    return {
        "resourceType": "Bundle",
        "type": "collection",
        "meta": {"tag": [{"code": "synthetic", "display": "Educational synthetic cohort"}]},
        "entry": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a fixed FHIR cardiology cohort.")
    parser.add_argument("--patients", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/cohort_fhir.json")
    args = parser.parse_args()

    bundle = build_bundle(args.patients, args.seed)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, indent=2)
    print(f"Wrote {args.out}: {args.patients} patients, "
          f"{len(bundle['entry'])} FHIR resources (seed={args.seed}).")


if __name__ == "__main__":
    main()