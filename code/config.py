
"""Configuration paths and runtime settings for the Marketing Budget Allocation Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CODE_DIR: Path = REPO_ROOT / "code"
DATASET_DIR: Path = REPO_ROOT / "dataset"

MARKETING_REQUESTS_CSV: Path = DATASET_DIR / "marketing_requests.csv"
SAMPLE_MARKETING_REQUESTS_CSV: Path = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV: Path = DATASET_DIR / "sample_output.csv"
OUTPUT_TEMPLATE_CSV: Path = DATASET_DIR / "output.csv"
CAMPAIGN_BRIEFS_DIR: Path = DATASET_DIR / "campaign_briefs"
MEDIA_DIR: Path = DATASET_DIR / "media"

SQLITE_DB_FILES: dict[str, Path] = {
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

OUTPUT_CSV_PATH: Path = REPO_ROOT / "output.csv"
TRACES_DIR: Path = CODE_DIR / "traces"
CACHE_DIR: Path = CODE_DIR / "cache"
CREATIVE_CACHE_PATH: Path = CACHE_DIR / "creative_cache.json"

OUTPUT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

# Approximate USD per 1M tokens for reporting.
# These are estimates, not guaranteed current API prices.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
}


def load_env_files() -> None:
    """Load .env files without overwriting existing environment variables."""
    for env_path in (REPO_ROOT / ".env", CODE_DIR / ".env"):
        if not env_path.is_file():
            continue

        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = val


def redact_secrets(text: str) -> str:
    """Mask configured API keys in logs, traces and error messages."""
    if not text:
        return text

    masked = text

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        secret = os.environ.get(env_name)

        if secret and len(secret) >= 6:
            masked = masked.replace(secret, "[REDACTED_API_KEY]")

    return masked


# Load .env before reading model settings.
load_env_files()


@dataclass(frozen=True)
class GeminiRuntimeConfig:
    """Runtime settings for Gemini API calls."""

    model: str = os.environ.get(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    )

    creative_model: str = os.environ.get(
        "GEMINI_CREATIVE_MODEL",
        "gemini-3.5-flash-lite",
    )

    api_key_env_var: str = "GEMINI_API_KEY"
    temperature: float = 0.0
    timeout_seconds: float = 60.0
    max_retries: int = 3

    def get_api_key(self) -> str | None:
        """Return the API key without printing or logging it."""
        load_env_files()

        return (
            os.environ.get(self.api_key_env_var)
            or os.environ.get("GOOGLE_API_KEY")
        )
