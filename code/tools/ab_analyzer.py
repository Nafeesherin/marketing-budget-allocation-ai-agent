"""Deterministic A/B test analyzer and controlled experiment proposal helper."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from code.models.schemas import (
    ABTestArmRow,
    CaseEvidenceBundle,
    ComparisonItem,
    DeliveryRecord,
    OutcomeReport,
    SecondaryReport,
)
from code.tools.metrics_engine import EvaluatedPlacement, evaluate_delivery_group


@dataclass(frozen=True)
class ABArmSummary:
    """Pooled performance summary for one arm in a completed A/B comparison."""

    arm_id: str
    ad_id: str
    scope_id: str
    delivery_ids: tuple[str, ...]
    spend_usd: float
    qualifying_outcomes: int | None
    primary_value: float | int | None
    primary_status: str
    secondary_numerator: int | None
    secondary_denominator: int | None
    secondary_rate_pct: float | None
    secondary_status: str
    meets_limit: bool | None


@dataclass(frozen=True)
class AnalyzedABComparison:
    """Full structured analysis of a completed A/B comparison from ab_tests.sqlite."""

    comparison_id: str
    arms: list[ABArmSummary]
    comparison_item: ComparisonItem
    is_confounded: bool
    evidence_ids: tuple[str, ...]


def _extract_varied_and_fixed(rows: list[ABTestArmRow]) -> tuple[list[str], list[str], bool]:
    """Parse changed_element and held_fixed prose into concise list fields."""
    changed_texts = {r.changed_element.strip() for r in rows if r.changed_element.strip()}
    fixed_texts = {r.held_fixed.strip() for r in rows if r.held_fixed.strip()}

    varied: list[str] = []
    for txt in sorted(changed_texts):
        # Extract the clearest sentence describing the manipulated change.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if s.strip()]
        specific = [
            s
            for s in sentences
            if any(
                kw in s.lower()
                for kw in ("changed", "varied", "differ", "attachment", "opening", "caption", "cta", "flavor", "only ")
            )
        ]
        varied.append(specific[-1] if specific else sentences[-1])

    # Deduplicate if control and treatment share identical changed_element phrasing.
    varied = list(dict.fromkeys(varied))

    held_fixed: list[str] = []
    for txt in sorted(fixed_texts):
        m = re.search(r"shared\s+([^.]+)", txt, flags=re.IGNORECASE)
        if m:
            raw_items = re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(1).strip())
            for item in raw_items:
                cleaned = item.strip(" .")
                if cleaned:
                    held_fixed.append(cleaned)
        else:
            held_fixed.append(txt)
    held_fixed = list(dict.fromkeys(held_fixed))

    # Flag potential confounding if text explicitly notes multiple simultaneous changes.
    combined = " ".join(changed_texts).lower()
    is_confounded = any(
        marker in combined
        for marker in ("also changed", "differ in", "both the", "two changes", "multiple")
    )
    return varied, held_fixed, is_confounded


def analyze_ab_tests(
    bundle: CaseEvidenceBundle,
    unit_value_override: dict[str, float] | None = None,
) -> list[AnalyzedABComparison]:
    """Analyze all cutoff-valid completed A/B comparisons in bundle.ab_test_rows."""
    if not bundle.ab_test_rows:
        return []

    req = bundle.request
    scope_by_id = {s.scope_id: s for s in bundle.client_scopes}
    delivery_by_id: dict[str, DeliveryRecord] = {d.delivery_id: d for d in bundle.deliveries}
    outcome_by_delivery: dict[str, OutcomeReport] = {
        r.delivery_id: r
        for r in bundle.outcome_reports
        if r.event == req.success_event and r.stage == "outcome"
    }
    secondary_by_delivery: dict[str, SecondaryReport] = {
        r.delivery_id: r
        for r in bundle.secondary_reports
        if r.metric == req.secondary_metric
    }

    by_comp: dict[str, list[ABTestArmRow]] = {}
    for row in bundle.ab_test_rows:
        by_comp.setdefault(row.comparison_id, []).append(row)

    results: list[AnalyzedABComparison] = []
    for comp_id in sorted(by_comp.keys()):
        comp_rows = by_comp[comp_id]
        by_arm: dict[str, list[ABTestArmRow]] = {}
        for r in comp_rows:
            by_arm.setdefault(r.arm_id, []).append(r)

        arm_summaries: list[ABArmSummary] = []
        ev_ids: list[str] = [comp_id]
        finding_parts: list[str] = []

        for arm_id in sorted(by_arm.keys()):
            arm_rows = by_arm[arm_id]
            arm_deliveries = [
                delivery_by_id[r.delivery_id]
                for r in arm_rows
                if r.delivery_id in delivery_by_id
            ]
            if not arm_deliveries:
                continue
            first_del = arm_deliveries[0]
            scope = scope_by_id[first_del.scope_id]
            evaluated = evaluate_delivery_group(
                ad_id=first_del.ad_id,
                scope=scope,
                deliveries=arm_deliveries,
                bundle=bundle,
                outcome_by_delivery=outcome_by_delivery,
                secondary_by_delivery=secondary_by_delivery,
                unit_value_override=unit_value_override,
            )
            dm = evaluated.decision_metric
            pooled = evaluated.pooled
            ev_ids.extend(pooled.delivery_ids)
            ev_ids.extend(pooled.outcome_report_ids)
            ev_ids.extend(pooled.secondary_report_ids)

            summary = ABArmSummary(
                arm_id=arm_id,
                ad_id=first_del.ad_id,
                scope_id=first_del.scope_id,
                delivery_ids=pooled.delivery_ids,
                spend_usd=pooled.spend_usd,
                qualifying_outcomes=pooled.qualifying_outcomes,
                primary_value=dm.primary.value,
                primary_status=dm.primary.status,
                secondary_numerator=pooled.secondary_numerator,
                secondary_denominator=pooled.secondary_denominator,
                secondary_rate_pct=pooled.secondary_rate_pct,
                secondary_status=dm.secondary.status,
                meets_limit=dm.secondary.meets_limit,
            )
            arm_summaries.append(summary)

            sec_desc = (
                f"{pooled.secondary_rate_pct}% ({pooled.secondary_numerator}/{pooled.secondary_denominator}, "
                f"{'passes' if dm.secondary.meets_limit else 'fails'} {req.secondary_operator} {dm.secondary.limit}%)"
                if pooled.secondary_status == "confirmed"
                else f"secondary {pooled.secondary_status}"
            )
            prim_desc = (
                f"${dm.primary.value}" if dm.primary.unit == "USD" else f"{dm.primary.value}"
            )
            finding_parts.append(
                f"{arm_id} ({first_del.ad_id}, spend ${pooled.spend_usd:g}, "
                f"outcomes={pooled.qualifying_outcomes}): {req.objective}={prim_desc}, {sec_desc}"
            )

        varied, held_fixed, is_confounded = _extract_varied_and_fixed(comp_rows)
        comp_item = ComparisonItem(
            status="analyzed",
            comparison_id=comp_id,
            arms=[a.arm_id for a in arm_summaries],
            varied=varied,
            held_fixed=held_fixed,
            finding="; ".join(finding_parts),
        )
        results.append(
            AnalyzedABComparison(
                comparison_id=comp_id,
                arms=arm_summaries,
                comparison_item=comp_item,
                is_confounded=is_confounded,
                evidence_ids=tuple(dict.fromkeys(ev_ids)),
            )
        )
    return results


def evaluate_test_feasibility(
    test_cost_usd: float | None,
    available_for_test_usd: float | None,
    expected_settle_date: date | None = None,
    test_deadline: date | None = None,
) -> tuple[bool | None, bool | None]:
    """Evaluate budget and deadline feasibility for a proposed A/B test."""
    fits_budget: bool | None = None
    if test_cost_usd is not None and available_for_test_usd is not None:
        fits_budget = float(available_for_test_usd) >= float(test_cost_usd) - 1e-9

    fits_deadline: bool | None = None
    if expected_settle_date is not None and test_deadline is not None:
        fits_deadline = expected_settle_date <= test_deadline

    return fits_budget, fits_deadline


def build_proposed_comparison(
    arms: list[str],
    varied: list[str],
    held_fixed: list[str],
    decision_rule: str,
    estimated_cost_usd: float | int | None = None,
    available_for_test_usd: float | int | None = None,
    fits_deadline: bool | None = None,
) -> ComparisonItem:
    """Build a schema-compliant proposed A/B test ComparisonItem."""
    fits_budget, _ = evaluate_test_feasibility(
        float(estimated_cost_usd) if estimated_cost_usd is not None else None,
        float(available_for_test_usd) if available_for_test_usd is not None else None,
    )
    kwargs: dict[str, object] = {
        "status": "proposed",
        "comparison_id": None,
        "arms": arms,
        "varied": varied,
        "held_fixed": held_fixed,
        "decision_rule": decision_rule,
    }
    if estimated_cost_usd is not None:
        kwargs["estimated_cost_usd"] = estimated_cost_usd
    if available_for_test_usd is not None:
        kwargs["available_for_test_usd"] = available_for_test_usd
    if fits_budget is not None:
        kwargs["fits_budget"] = fits_budget
    if fits_deadline is not None:
        kwargs["fits_deadline"] = fits_deadline
    return ComparisonItem(**kwargs)


def detect_test_request(question: str) -> bool:
    """Return True when the request explicitly asks to propose or evaluate a future test."""
    q = question.lower()
    markers = (
        "propose",
        "recommend a ",
        "recommend an ",
        "future test",
        "follow-up",
        "opening-shot test",
        "opening edit",
        "what to test",
        "what a/b test",
        "test next",
        "two-arm",
        "test arms",
        "testable",
        "experiment",
        "controlled test",
        "for each arm",
        "per-arm",
        "price the test",
        "design a test",
        "design a comparison",
        "test slot",
    )
    return any(m in q for m in markers)


def suggest_ab_test_proposal(
    bundle: CaseEvidenceBundle,
    placements: list[EvaluatedPlacement],
    unallocated_budget_usd: float | int,
    test_cost_usd: float | int | None = None,
    fits_deadline: bool | None = None,
) -> ComparisonItem | None:
    """Generate a baseline controlled A/B test proposal when the request calls for one."""
    if not detect_test_request(bundle.request.question):
        return None

    req = bundle.request
    # Check if video segment CTA data suggests an opening-scene edit on a specific delivery.
    best_seg = None
    if bundle.video_segment_metrics:
        later_segs = [s for s in bundle.video_segment_metrics if s.segment_start_ms > 0 and (s.cta_clicks or 0) > 0]
        if later_segs:
            best_seg = max(
                later_segs,
                key=lambda s: ((s.cta_clicks or 0) / max(s.playbacks_at_start, 1), s.cta_clicks or 0),
            )

    # Choose anchor placement: match best_seg's delivery if present, else highest-ranked compliant placement.
    anchor: EvaluatedPlacement | None = None
    if best_seg is not None:
        anchor = next(
            (p for p in placements if best_seg.delivery_id in p.pooled.delivery_ids),
            None,
        )
    if anchor is None:
        compliant = [
            p
            for p in placements
            if p.decision_metric.secondary.meets_limit is True
            and p.decision_metric.primary.status == "confirmed"
            and p.primary_per_dollar is not None
        ]
        if compliant:
            anchor = max(compliant, key=lambda p: p.primary_per_dollar or -1.0)
        elif placements:
            anchor = placements[0]

    scope_desc = (
        f"{anchor.scope.region or anchor.scope.country} {anchor.scope.audience}"
        if anchor is not None
        else "eligible target audience"
    )
    ad_ref = anchor.ad_variant_id if anchor is not None else "current winning ad"

    if best_seg is not None:
        arms = [f"Current {ad_ref} opening", f"{ad_ref} opening with segment {best_seg.timestamp_range}"]
        varied = ["opening scene"]
        held_fixed = [scope_desc, "copy", "CTA", "offer", "placement"]
    else:
        arms = [f"Control ({ad_ref})", f"Treatment ({ad_ref} single-element edit)"]
        varied = ["tested creative element"]
        held_fixed = [scope_desc, "placement", "offer", "delivery dates", "arm spend"]

    limit_str = (
        int(req.secondary_limit_pct)
        if float(req.secondary_limit_pct).is_integer()
        else req.secondary_limit_pct
    )
    if req.objective == "cost_per_outcome":
        obj_phrase = f"lowers cost per {req.success_event}"
    elif req.objective == "max_confirmed_outcomes":
        obj_phrase = f"increases confirmed {req.success_event} outcomes"
    else:
        obj_phrase = f"increases net value for {req.success_event}"

    decision_rule = (
        f"Switch to treatment if it {obj_phrase} and {req.secondary_metric} "
        f"stays {req.secondary_operator} {limit_str}% after both arms settle."
    )

    return build_proposed_comparison(
        arms=arms,
        varied=varied,
        held_fixed=held_fixed,
        decision_rule=decision_rule,
        estimated_cost_usd=test_cost_usd,
        available_for_test_usd=unallocated_budget_usd if test_cost_usd is not None else None,
        fits_deadline=fits_deadline,
    )
