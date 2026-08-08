"""Central configuration.

Reads settings from Streamlit secrets when running on Streamlit Cloud, and
falls back to environment variables otherwise. Nothing here needs a local
install: on Streamlit Community Cloud you set these under Settings -> Secrets.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _get(key: str, default: str = "") -> str:
    """Look up a setting in Streamlit secrets first, then the environment."""
    try:
        import streamlit as st  # imported lazily so non-Streamlit runs still work

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        # Streamlit not installed, or no secrets file (e.g. plain CI run).
        pass
    return os.environ.get(key, default)


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    router_model: str
    reasoning_model: str
    embedding_model: str
    fhir_base_url: str
    hosted_dataset_url: str
    max_patients: int

    @property
    def has_api_key(self) -> bool:
        """When False, the pipeline runs in a deterministic, offline demo mode."""
        return bool(self.openrouter_api_key)


def load_settings() -> Settings:
    return Settings(
        openrouter_api_key=_get("OPENROUTER_API_KEY", ""),
        router_model=_get("ROUTER_MODEL", "openai/gpt-oss-20b:free"),
        reasoning_model=_get("REASONING_MODEL", "openai/gpt-oss-120b:free"),
        embedding_model=_get("EMBEDDING_MODEL", "nvidia/nemotron-3-embed-1b:free"),
        fhir_base_url=_get("FHIR_BASE_URL", "https://hapi.fhir.org/baseR4"),
        hosted_dataset_url=_get("HOSTED_DATASET_URL", ""),
        max_patients=int(_get("MAX_PATIENTS", "25")),
    )


SETTINGS = load_settings()
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
