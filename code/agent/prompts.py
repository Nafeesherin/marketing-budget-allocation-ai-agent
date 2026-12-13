"""Prompt templates for Gemini requirement extraction and grounded campaign synthesis."""

from __future__ import annotations

import json
from typing import Any

SYNTHESIS_SYSTEM_PROMPT = """You are a senior marketing agency analyst producing a structured budget and creative plan.

STRICT RULES:
1. NEVER invent or alter numerical calculations. Use ONLY the verified numbers provided in `deterministic_metrics`, `deterministic_allocations`, `unallocated_budget_usd`, `analyzed_ab_tests`, and `test_feasibility`.
2. Respect the `as_of` cutoff date. NEVER reference post-cutoff reports or IDs not listed in `allowed_source_ids`.
3. For `creative_recommendations`:
   - Only cite visual details that appear in `creative_observations` where status is "inspected" or "cached".
   - If media status is "api_unavailable" or "missing_asset", rely ONLY on `ad_copy`, `cta`, and `video_segment_metrics` timestamps/counts—NEVER invent visual scenes.
   - Each entry must have keys: "ad_variant_id" (string or null), "element", "proposed_change", and optional "reference", "reason", "source_id" (must be in `allowed_source_ids`).
4. For `comparisons`:
   - Preserve exact `comparison_id`, `status`, and numeric `estimated_cost_usd`/`available_for_test_usd`/`fits_budget`/`fits_deadline` from `ab_context`.
   - For `"analyzed"` tests, report primary and secondary metrics, counts/spend, and which arms pass/fail the secondary limit.
   - For `"proposed"` tests, isolate one clear change, list what is held fixed, and state a concrete `decision_rule`.
5. For `evidence_refs`: list `{"source_id": ..., "detail": ...}` using ONLY IDs in `allowed_source_ids`.
6. For `rationale`: write 2-4 crisp, factual sentences answering all parts of `question` (including any counterfactuals, ratios, tolerances, or pending report explanations) grounded in the provided data.
7. Return a single JSON object with keys:
   "creative_recommendations", "comparisons", "evidence_refs", "rationale".
"""


def build_synthesis_user_prompt(context_payload: dict[str, Any]) -> str:
    """Serialize the grounded case context into a concise JSON prompt for Gemini."""
    return (
        "Analyze the following verified campaign case context and return the JSON object with keys "
        '"creative_recommendations", "comparisons", "evidence_refs", and "rationale".\n\n'
        + json.dumps(context_payload, ensure_ascii=False, indent=2)
    )
