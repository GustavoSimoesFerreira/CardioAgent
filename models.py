"""Shared, source-agnostic patient model.

Both the live FHIR client and the hosted-dataset loader normalize into these
structures, so the rest of the pipeline never has to know where the data came
from.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Patient:
    id: str
    age: int
    sex: str  # "male" | "female"
    conditions: list[str] = field(default_factory=list)  # normalized labels
    medications: list[str] = field(default_factory=list)
    # Latest numeric observations (may be None if not recorded)
    ldl_mg_dl: Optional[float] = None
    sbp_mm_hg: Optional[float] = None  # systolic blood pressure
    dbp_mm_hg: Optional[float] = None  # diastolic blood pressure

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Patient":
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in allowed})


@dataclass
class RiskFlag:
    name: str            # e.g. "High stroke risk (CHA2DS2-VASc)"
    severity: str        # "info" | "warning" | "high"
    detail: str          # human-readable explanation
    score: Optional[float] = None
    guideline: str = ""  # cited guideline excerpt id, filled by the RAG agent


@dataclass
class PatientResult:
    patient: Patient
    summary: str
    flags: list[RiskFlag] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "patient": self.patient.to_dict(),
            "summary": self.summary,
            "flags": [asdict(f) for f in self.flags],
        }
