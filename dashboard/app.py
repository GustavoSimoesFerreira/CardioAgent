"""CardioAgent dashboard (Streamlit Community Cloud entry point).

Loads pre-computed results.json for an instant first paint, with a button to
re-run the live pipeline. Shows cohort-level analytics, a risk-ranked table,
per-patient drill-down, and the model-governance evaluation.
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd
import streamlit as st

# Make the project root importable when Streamlit runs dashboard/app.py.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import risk_rules  # noqa: E402
from config import SETTINGS  # noqa: E402
from evaluation.metrics import evaluate_results  # noqa: E402
from models import Patient  # noqa: E402
from pipeline.run import run as run_pipeline  # noqa: E402

_RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "results.json")

st.set_page_config(page_title="CardioAgent", page_icon="🫀", layout="wide")


def load_results() -> dict | None:
    if os.path.exists(_RESULTS_PATH):
        with open(_RESULTS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return None


@st.cache_data(show_spinner=False)
def _risk_score(patient_dict: dict) -> float:
    return risk_rules.simplified_10yr_risk(Patient.from_dict(patient_dict))


# --- Header ------------------------------------------------------------------
st.title("🫀 CardioAgent")
st.caption(
    "Agentic cardiovascular decision-support demo · synthetic data only · "
    "not a medical device"
)

payload = load_results()

with st.sidebar:
    st.header("Pipeline")
    if payload:
        st.write(f"**Source:** {payload.get('source', '—')}")
        st.write(f"**Mode:** {payload.get('mode', '—')}")
        st.write(f"**Prompt version:** {payload.get('prompt_version', '—')}")
        st.write(f"**Patients:** {payload.get('patient_count', 0)}")
        st.write(f"**Generated:** {payload.get('generated_at', '—')[:19]}")
    else:
        st.info("No cached results yet. Run the pipeline to populate the dashboard.")

    if not SETTINGS.has_api_key:
        st.warning("No OpenRouter key set — running in offline deterministic mode.")

    if st.button("🔄 Refresh cohort (run pipeline)", use_container_width=True):
        with st.spinner("Fetching patients and running agents…"):
            payload = run_pipeline(prefer_live=True, write=True)
        st.cache_data.clear()
        st.success("Pipeline finished.")

if not payload:
    st.stop()

results = payload["results"]

# --- Build a flat frame for cohort analytics ---------------------------------
rows = []
all_conditions: list[str] = []
for r in results:
    p = r["patient"]
    all_conditions.extend(p["conditions"])
    rows.append({
        "id": p["id"],
        "age": p["age"],
        "sex": p["sex"],
        "conditions": ", ".join(p["conditions"]) or "—",
        "flags": len(r["flags"]),
        "high_flags": sum(1 for f in r["flags"] if f["severity"] == "high"),
        "risk_%": _risk_score(p),
    })
df = pd.DataFrame(rows).sort_values("risk_%", ascending=False)

# --- Cohort overview ---------------------------------------------------------
st.subheader("Cohort overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Patients", len(df))
c2.metric("With ≥1 flag", int((df["flags"] > 0).sum()))
c3.metric("High-severity flags", int(df["high_flags"].sum()))
c4.metric("Mean 10-yr risk", f"{df['risk_%'].mean():.1f}%")

col_a, col_b = st.columns(2)
with col_a:
    st.caption("Condition frequency")
    if all_conditions:
        freq = pd.Series(all_conditions).value_counts()
        st.bar_chart(freq)
    else:
        st.write("No conditions recorded.")
with col_b:
    st.caption("Patients by risk (descending)")
    st.bar_chart(df.set_index("id")["risk_%"])

# --- Risk-ranked table -------------------------------------------------------
st.subheader("Risk-ranked patients")
st.dataframe(df, use_container_width=True, hide_index=True)

# --- Per-patient drill-down --------------------------------------------------
st.subheader("Patient detail")
selected = st.selectbox("Select a patient", df["id"].tolist())
result = next(r for r in results if r["patient"]["id"] == selected)

st.markdown(f"**Summary** — {result['summary']}")
if result["flags"]:
    for f in result["flags"]:
        icon = {"high": "🔴", "warning": "🟠", "info": "🔵"}.get(f["severity"], "⚪")
        guideline = f" · _guideline: {f['guideline']}_" if f.get("guideline") else ""
        st.markdown(f"{icon} **{f['name']}** — {f['detail']}{guideline}")
else:
    st.markdown("_No risk flags fired for this patient._")

# --- Evaluation / governance -------------------------------------------------
st.subheader("Evaluation & governance")
metrics = evaluate_results(payload)
m1, m2, m3 = st.columns(3)
m1.metric("Precision", metrics["precision"])
m2.metric("Recall", metrics["recall"])
m3.metric("F1", metrics["f1"])
st.caption(
    "Agent flags checked against the deterministic rules engine "
    "(the ground truth). Confusion: "
    f"TP={metrics['confusion']['tp']}, "
    f"FP={metrics['confusion']['fp']}, "
    f"FN={metrics['confusion']['fn']}."
)

st.divider()
st.caption(
    "⚠️ Educational demonstration using synthetic patients only. Risk scores are "
    "simplified and not validated calculators. Not for clinical use."
)
