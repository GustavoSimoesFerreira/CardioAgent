# CardioAgent

**An open, fully cloud-hosted agentic-AI pipeline for cardiovascular clinical decision support — synthetic FHIR patients pulled over a public API, OpenRouter LLMs for both reasoning and RAG, and an interactive dashboard deployed on Streamlit Community Cloud. No local installation required.**

> ⚠️ **Educational project.** It uses **synthetic patient data only** and is **not** a medical device or a production clinical tool. See [Responsible AI & Limitations](#responsible-ai--limitations).

---

## Overview

CardioAgent demonstrates an end-to-end, agent-based analytics workflow for a cardiology cohort. It fetches synthetic cardiovascular patients from a public FHIR API, runs a multi-agent pipeline over each patient's record to produce a structured summary and guideline-grounded risk flags, evaluates its own output against rule-derived labels, and presents everything in an interactive dashboard.

Everything runs through hosted APIs and cloud services — the data comes over HTTP, the LLM and embedding calls go to OpenRouter, and the dashboard runs on Streamlit Community Cloud. The entire project can be built, configured, and deployed from a browser, with nothing installed on your machine.

The project was designed to exercise, in one reproducible repo, the three capabilities most relevant to modern healthcare AI work:

- **Cohort analytics & patient identification** — segmentation and risk stratification over a real clinical data standard (FHIR).
- **Generative & agentic AI** — multi-agent orchestration, prompt engineering, and Retrieval-Augmented Generation (RAG) with semantic search over clinical guidelines.
- **Model evaluation & governance** — quantitative evaluation of agent output, prompt versioning, and run logging (responsible-AI hygiene).

Every dependency is free, and the data requires **no credentialing** — anyone can deploy and run it straight from the browser.

---

## Architecture

```
Public FHIR API ──► Ingestion ──► Agent pipeline ──► Evaluation ──► Dashboard
(HAPI / mock.health  (HTTP)          │              (metrics)     (Streamlit
 or hosted dataset)                  │                             Cloud)
                       ┌─────────────┼──────────────┐
                       ▼             ▼              ▼
                 Summarizer     Risk agent      RAG agent
                   agent       (CHA₂DS₂-VASc,  (guideline grounding
                               ASCVD, LDL,      via OpenRouter
                               BP, drug-drug)   embeddings)

        All LLM + embedding calls ──► OpenRouter (one API key)
```

### Agents (via OpenRouter)

- **Summarizer agent** — reads each patient's FHIR history and produces a concise, structured clinical summary.
- **Risk agent** — flags cardiovascular risks using established, transparent clinical rules: **CHA₂DS₂-VASc** (stroke risk in atrial fibrillation), an **ASCVD**-style 10-year risk estimate, LDL vs. target, uncontrolled blood pressure, and basic drug–drug interaction checks (e.g., anticoagulants).
- **RAG agent** — grounds each flag against excerpts of public cardiology guidelines (e.g., ACC/AHA or ESC), so alerts cite a source rather than relying on the model's memory. Guideline excerpts and queries are embedded via OpenRouter's `/embeddings` endpoint and matched with in-memory cosine similarity — no vector database or local embedding model needed.

A lightweight router model dispatches work; a stronger model handles reasoning. Model IDs are configurable (see [Configuration](#configuration)).

---

## Data

Data is fetched over HTTP — nothing is generated locally. The ingestion layer supports two synthetic FHIR sources and falls back automatically if the live one is unavailable:

- **Live FHIR API (primary):** a public [HAPI FHIR test server](https://hapi.fhir.org/baseR4) or [mock.health](https://mock.health) — both host Synthea-generated synthetic patients queryable via standard FHIR REST calls. This demonstrates real FHIR interoperability. Note that public HAPI is a shared, non-production server that is periodically purged and rate-limited, so results are not guaranteed to be stable or cardiology-rich.
- **Hosted dataset (fallback / reproducibility):** a fixed, seeded synthetic cardiology cohort of 100 patients, generated as a FHIR R4 Bundle by `tools/generate_cohort.py`, published as a GitHub release asset and fetched over HTTP. Deterministic (same seed → same cohort), so it guarantees a reproducible run regardless of the live server's state.

**Focus cohort:** cardiovascular conditions — heart failure, coronary artery disease, hypertension, atrial fibrillation, and myocardial infarction — plus common comorbidities (diabetes, dyslipidemia).

**Why synthetic:** it keeps the project privacy-safe, which is a hard requirement given that free OpenRouter models may log usage (see [Responsible AI & Limitations](#responsible-ai--limitations)). No real, identifiable patient data is ever sent through the pipeline.

---

## Tech stack (100% free & open source)

| Layer | Tool | Where it runs |
|---|---|---|
| Synthetic data | Public FHIR API (HAPI / mock.health) or generated FHIR Bundle cohort | Fetched over HTTP |
| Agent orchestration | LangGraph *(or CrewAI)* | Streamlit Cloud runtime |
| LLM access | OpenRouter (free-tier models) | Hosted API |
| Embeddings / semantic search | OpenRouter `/embeddings` + in-memory cosine similarity | Hosted API |
| Dashboard | Streamlit | Streamlit Community Cloud |
| Deployment | Streamlit Community Cloud | Cloud (connects to GitHub) |

Nothing on this list requires a local install. Streamlit Community Cloud installs `requirements.txt` in its own environment when it deploys from your GitHub repo.

---

## Features

- Synthetic cardiology cohort pulled over a public FHIR API, with automatic fallback to a hosted dataset.
- Multi-agent pipeline: summarization → guideline-grounded risk flagging.
- RAG over public cardiology guidelines (OpenRouter embeddings) with cited sources for each alert.
- Cohort dashboard: condition and risk-factor distribution, patient risk ranking, and per-patient drill-down showing the summary and each justified alert.
- Evaluation layer: agreement of agent flags against rule-derived labels, prompt versioning, and per-run logging.
- Cached / pre-computed results so the dashboard loads instantly and stays within free-tier rate limits.

---

## Project structure

```
cardio-agent/
├── ingestion/        # FHIR API client (live + hosted Bundle + bundled fallback)
├── agents/           # Summarizer, risk, and RAG agents + prompts
├── rag/              # Guideline excerpts + OpenRouter embeddings + cosine search
├── pipeline/         # Orchestration over the cohort
├── evaluation/       # Metrics, prompt versioning, run logs
├── dashboard/        # Streamlit app (entry point for Streamlit Cloud)
├── tools/            # generate_cohort.py — builds the fixed FHIR Bundle cohort
├── data/
│   ├── guidelines/   # Public cardiology guideline excerpts
│   ├── sample_cohort.json  # 8-patient bundled fallback (committed)
│   └── results.json  # Pre-computed pipeline output (committed for instant load)
├── requirements.txt
└── README.md
```

---

The whole thing is set up and deployed from the browser — no terminal, no local install.

### What you need
- A [GitHub](https://github.com) account (to host the repo)
- A free [OpenRouter](https://openrouter.ai) API key (email sign-up, no credit card)
- A free [Streamlit Community Cloud](https://streamlit.io/cloud) account (log in with GitHub)

### 1. Get the repo onto your GitHub
Fork or copy this repository into your own GitHub account using the GitHub web interface. You never have to clone it locally.

### 2. Deploy on Streamlit Community Cloud
Log in to Streamlit Community Cloud with GitHub, click **New app**, and point it at your repo with `dashboard/app.py` as the entry point. Streamlit installs `requirements.txt` in its own environment and runs the app for you.

### 3. Add your secrets
In the app's **Settings → Secrets** on Streamlit Cloud, add your configuration — this is where the OpenRouter key lives, never on your machine:

```toml
OPENROUTER_API_KEY = "your_key_here"
ROUTER_MODEL = "openai/gpt-oss-20b:free"
REASONING_MODEL = "openai/gpt-oss-120b:free"
EMBEDDING_MODEL = "nvidia/nemotron-3-embed-1b:free"
FHIR_BASE_URL = "https://hapi.fhir.org/baseR4"
HOSTED_DATASET_URL = "https://github.com/<user>/cardio-agent/releases/download/v1/cohort_fhir.json"
```

> **Note:** OpenRouter's free model lineup rotates and IDs can be delisted without notice. Keep a paid-tier fallback configured, or use OpenRouter's `openrouter/free` auto-router, so the pipeline keeps working if a specific `:free` model disappears.

### Optional: generate the hosted fallback cohort
The hosted dataset is optional — without it, the app falls back to the 8-patient sample committed in `data/`. To create the full 100-patient cohort, run the generator once (standard-library only, no install beyond the repo):

```bash
python -m tools.generate_cohort --patients 100 --seed 42 --out data/cohort_fhir.json
```

Then upload `data/cohort_fhir.json` as a **GitHub release asset** and set `HOSTED_DATASET_URL` to its direct download URL. The file is git-ignored on purpose: it lives on the release, not in the repo.

### 4. Use the app
The dashboard loads instantly from the committed `data/results.json`. A **Refresh cohort** button re-runs the live pipeline — fetching patients from the FHIR API and calling OpenRouter — while respecting free-tier rate limits by processing a modest batch and caching results.

### Editing later
Change any file directly in the GitHub web editor; Streamlit Cloud redeploys automatically on each commit. Everything stays in the browser.

---

## Evaluation & governance

The `evaluation/` module compares each risk agent's flags against labels derived directly from the FHIR data and the encoded clinical rules, reporting agreement metrics and a confusion matrix. Prompts are versioned and every run is logged, so results are traceable and reproducible — a small but deliberate nod to responsible-AI practice.

---

## Responsible AI & Limitations

- **Synthetic data only.** No real patient data is used. Free OpenRouter models may log requests for training, which is precisely why real or identifiable clinical data must **never** be sent through this pipeline. Where supported, requests set OpenRouter's `data_collection: "deny"` routing option, but this is not a guarantee on free models.
- **Public FHIR servers are shared and non-production.** The HAPI test server is periodically purged and must never receive real or confidential data; only synthetic patients flow through it.
- **Not a medical device.** Output is for demonstration and education, not clinical use. Clinical decisions must involve qualified professionals.
- **Transparent rules over black-box scoring.** Risk logic uses published, interpretable scores (e.g., CHA₂DS₂-VASc) so every flag can be traced to a rule and a guideline source.
- **Free-tier constraints.** Rate limits and model availability change without notice; treat any specific model ID as a moving target and keep a fallback.

---

## License

MIT — see [`LICENSE`](LICENSE).