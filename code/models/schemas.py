"""Data models and validation schemas for inputs, evidence bundles, and output.csv."""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from code.config import OUTPUT_CSV_COLUMNS

ObjectiveType = Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
SecondaryOperator = Literal["<=", ">="]
MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


def _compact_json(items: list[BaseModel]) -> str:
    """Serialize Pydantic items as compact single-line JSON preserving explicit nulls."""
    payload = [item.model_dump(mode="json", exclude_unset=True) for item in items]
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def _format_num(value: float | int) -> float | int:
    """Format whole-number floats cleanly as int for CSV output parity."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return round(value, 2) if isinstance(value, float) else value


class MarketingRequest(BaseModel):
    """One row from marketing_requests.csv or sample_marketing_requests.csv."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    campaign_id: str
    question: str
    as_of: date
    decision_deadline: date
    budget_usd: float = Field(ge=0)
    objective: ObjectiveType
    success_event: str
    outcome_value_usd: float | None = Field(default=None, ge=0)
    incentive_cost_usd: float | None = Field(default=None, ge=0)
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: float = Field(ge=0, le=100)

    @field_validator("outcome_value_usd", "incentive_cost_usd", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: Any) -> Any:
        if value == "" or value is None:
            return None
        return value


class CampaignBrief(BaseModel):
    """Parsed metadata and raw Markdown content from dataset/campaign_briefs/*.md."""

    model_config = ConfigDict(extra="forbid")

    campaign_id: str
    title: str
    file_path: str
    about: str = ""
    primary_metric_text: str = ""
    qualifying_outcome_text: str = ""
    budget_text: str = ""
    raw_markdown: str


class CaseScope(BaseModel):
    """One row from case_scopes.sqlite (client scope or peer scope when case_id is None)."""

    model_config = ConfigDict(extra="forbid")

    scope_id: str
    case_id: str | None = None
    country: str
    region: str | None = None
    audience: str
    platform: str
    channel: str
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: bool | None = None
    max_spend_usd: float | None = Field(default=None, ge=0)

    @field_validator("eligible", mode="before")
    @classmethod
    def _int_to_bool(cls, value: Any) -> bool | None:
        if value is None:
            return None
        return bool(int(value))


class AdVariant(BaseModel):
    """One row from ads.sqlite."""

    model_config = ConfigDict(extra="forbid")

    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path: str = ""
    ad_source: Literal["campaign", "peer"]
    brand: str


class DeliveryRecord(BaseModel):
    """One row from delivery_report.sqlite."""

    model_config = ConfigDict(extra="forbid")

    delivery_id: str
    scope_id: str
    delivery_date: date
    impressions: int = Field(ge=0)
    clicks: int = Field(ge=0)
    interactions: int | None = Field(default=None, ge=0)
    video_starts: int | None = Field(default=None, ge=0)
    spend_usd: float = Field(ge=0)
    ad_id: str


class AdLimit(BaseModel):
    """One row from ad_limits.sqlite."""

    model_config = ConfigDict(extra="forbid")

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = Field(default=None, ge=0)
    remaining_capacity: int | None = Field(default=None, ge=0)
    effective_on: date
    reported_on: date
    reason: str


class OutcomeReport(BaseModel):
    """One row from outcome_reports.sqlite."""

    model_config = ConfigDict(extra="forbid")

    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None = Field(default=None, ge=0)
    reported_on: date
    settles_on: date | None = None
    measurement_definition: str | None = None


class SecondaryReport(BaseModel):
    """One row from secondary_reports.sqlite."""

    model_config = ConfigDict(extra="forbid")

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = Field(default=None, ge=0)
    denominator: int | None = Field(default=None, ge=0)
    window_days: int = Field(ge=0)
    reported_on: date
    settles_on: date | None = None


class ABTestArmRow(BaseModel):
    """One row from ab_tests.sqlite representing an arm-delivery assignment."""

    model_config = ConfigDict(extra="forbid")

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: date


class VideoSegmentMetric(BaseModel):
    """One row from video_segment_metrics.sqlite."""

    model_config = ConfigDict(extra="forbid")

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int = Field(ge=0)
    segment_end_ms: int = Field(gt=0)
    playbacks_at_start: int = Field(ge=0)
    playbacks_at_end: int = Field(ge=0)
    cta_clicks: int | None = Field(default=None, ge=0)
    reported_on: date

    @property
    def timestamp_range(self) -> str:
        """Format segment bounds as MM:SS–MM:SS (with tenths if non-whole seconds)."""
        def _fmt(ms: int) -> str:
            total_s = ms / 1000.0
            mins = int(total_s // 60)
            rem = total_s - mins * 60
            if rem.is_integer():
                return f"{mins:02d}:{int(rem):02d}"
            return f"{mins:02d}:{rem:04.1f}"

        return f"{_fmt(self.segment_start_ms)}–{_fmt(self.segment_end_ms)}"


class CaseEvidenceBundle(BaseModel):
    """Cutoff-filtered evidence bundle for a single marketing request."""

    model_config = ConfigDict(extra="forbid")

    request: MarketingRequest
    brief: CampaignBrief
    client_scopes: list[CaseScope]
    peer_scopes: list[CaseScope] = Field(default_factory=list)
    ads: list[AdVariant]
    deliveries: list[DeliveryRecord]
    peer_deliveries: list[DeliveryRecord] = Field(default_factory=list)
    active_ad_limits: list[AdLimit] = Field(default_factory=list)
    future_ad_limits: list[AdLimit] = Field(default_factory=list)
    outcome_reports: list[OutcomeReport] = Field(default_factory=list)
    secondary_reports: list[SecondaryReport] = Field(default_factory=list)
    ab_test_rows: list[ABTestArmRow] = Field(default_factory=list)
    video_segment_metrics: list[VideoSegmentMetric] = Field(default_factory=list)
    excluded_post_cutoff_ids: dict[str, list[str]] = Field(default_factory=dict)


# --- Output CSV contract models (see dataset/output_json.md & sample_output.csv) ---


class ScopeRef(BaseModel):
    """Scope reference object inside allocations_json and decision_metrics_json."""

    model_config = ConfigDict(extra="forbid")

    scope_id: str


class AllocationItem(BaseModel):
    """One funded placement entry in allocations_json."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int = Field(ge=0)


class PrimaryMetricEntry(BaseModel):
    """Primary objective metric structure in decision_metrics_json."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float | int | None
    unit: str
    status: MetricStatus


class SecondaryMetricEntry(BaseModel):
    """Secondary metric guard structure in decision_metrics_json."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float | int | None
    unit: str
    status: MetricStatus
    operator: SecondaryOperator
    limit: float | int
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricItem(BaseModel):
    """One ad+scope metric row in decision_metrics_json."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetricEntry
    secondary: SecondaryMetricEntry
    spend_usd: float | int | None = None
    qualifying_outcomes: int | None = None


class CreativeRecommendationItem(BaseModel):
    """One creative edit or new creative brief entry in creative_recommendations_json."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    """One analyzed or proposed A/B comparison entry in comparisons_json."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["analyzed", "proposed"]
    comparison_id: str | None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def _validate_status_fields(self) -> "ComparisonItem":
        if self.status == "analyzed" and not self.comparison_id:
            raise ValueError("Analyzed comparison must include comparison_id.")
        if self.status == "proposed" and self.comparison_id is not None:
            raise ValueError("Proposed comparison must have comparison_id=None.")
        return self


class EvidenceRefItem(BaseModel):
    """One citation entry in evidence_refs_json."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    detail: str


class CampaignPlanRow(BaseModel):
    """Validated representation of one row in output.csv."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float | int = Field(ge=0)
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    def reconciles_with(self, budget_usd: float, tol: float = 1e-6) -> bool:
        """Verify allocations + unallocated_budget_usd == budget_usd."""
        allocated = sum(float(item.allocation_usd) for item in self.allocations)
        return abs((allocated + float(self.unallocated_budget_usd)) - float(budget_usd)) <= tol

    def to_csv_dict(self) -> dict[str, Any]:
        """Convert to a flat dict matching the exact output.csv header."""
        row = {
            "case_id": self.case_id,
            "allocations_json": _compact_json(self.allocations),
            "unallocated_budget_usd": _format_num(self.unallocated_budget_usd),
            "decision_metrics_json": _compact_json(self.decision_metrics),
            "creative_recommendations_json": _compact_json(self.creative_recommendations),
            "comparisons_json": _compact_json(self.comparisons),
            "evidence_refs_json": _compact_json(self.evidence_refs),
            "rationale": self.rationale,
        }
        assert tuple(row.keys()) == OUTPUT_CSV_COLUMNS
        return row

    @classmethod
    def from_csv_dict(cls, row: dict[str, str]) -> "CampaignPlanRow":
        """Parse and validate a CSV row (e.g., from sample_output.csv or output.csv)."""
        unalloc_raw = float(row["unallocated_budget_usd"])
        unalloc: float | int = int(unalloc_raw) if unalloc_raw.is_integer() else unalloc_raw
        return cls(
            case_id=row["case_id"],
            allocations=[AllocationItem.model_validate(x) for x in json.loads(row["allocations_json"])],
            unallocated_budget_usd=unalloc,
            decision_metrics=[
                DecisionMetricItem.model_validate(x) for x in json.loads(row["decision_metrics_json"])
            ],
            creative_recommendations=[
                CreativeRecommendationItem.model_validate(x)
                for x in json.loads(row["creative_recommendations_json"])
            ],
            comparisons=[ComparisonItem.model_validate(x) for x in json.loads(row["comparisons_json"])],
            evidence_refs=[EvidenceRefItem.model_validate(x) for x in json.loads(row["evidence_refs_json"])],
            rationale=row["rationale"],
        )
