"""Deterministic performance metric calculator with cutoff and zero-division guards."""

from __future__ import annotations

from dataclasses import dataclass, field

from code.models.schemas import (
    CaseEvidenceBundle,
    CaseScope,
    DecisionMetricItem,
    DeliveryRecord,
    MetricStatus,
    OutcomeReport,
    PrimaryMetricEntry,
    ScopeRef,
    SecondaryMetricEntry,
    SecondaryOperator,
    SecondaryReport,
)


def evaluate_secondary_operator(
    numerator: int,
    denominator: int,
    operator: SecondaryOperator,
    limit_pct: float,
) -> bool:
    """Evaluate exact percentage ratio against the secondary limit without rounding artifacts."""
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    exact_pct = (numerator * 100.0) / denominator
    eps = 1e-9
    if operator == "<=":
        return exact_pct <= limit_pct + eps
    if operator == ">=":
        return exact_pct >= limit_pct - eps
    raise ValueError(f"Unsupported secondary operator: {operator}")


@dataclass(frozen=True)
class PooledDeliveryStats:
    """Aggregated raw delivery, outcome, and secondary counts across one or more deliveries."""

    delivery_ids: tuple[str, ...]
    spend_usd: float
    impressions: int
    clicks: int
    qualifying_outcomes: int | None
    outcome_status: MetricStatus
    outcome_report_ids: tuple[str, ...] = ()
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_rate_pct: float | None = None
    secondary_status: MetricStatus = "unavailable"
    secondary_report_ids: tuple[str, ...] = ()
    pending_settles_on: str | None = None


@dataclass(frozen=True)
class EvaluatedPlacement:
    """Computed primary/secondary decision metrics plus scope eligibility context."""

    ad_variant_id: str
    scope: CaseScope
    pooled: PooledDeliveryStats
    decision_metric: DecisionMetricItem
    primary_per_dollar: float | None = None
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)


def pool_deliveries(
    deliveries: list[DeliveryRecord],
    outcome_by_delivery: dict[str, OutcomeReport],
    secondary_by_delivery: dict[str, SecondaryReport],
) -> PooledDeliveryStats:
    """Pool spend, qualifying outcomes, and secondary numerator/denominator across deliveries."""
    delivery_ids = tuple(d.delivery_id for d in deliveries)
    spend_usd = sum(float(d.spend_usd) for d in deliveries)
    impressions = sum(int(d.impressions) for d in deliveries)
    clicks = sum(int(d.clicks) for d in deliveries)

    # Aggregate qualifying outcomes across all deliveries in the group.
    outcome_reports = [outcome_by_delivery.get(d.delivery_id) for d in deliveries]
    outcome_report_ids = tuple(r.report_id for r in outcome_reports if r is not None)
    if not deliveries or any(r is None for r in outcome_reports):
        qualifying_outcomes: int | None = None
        outcome_status: MetricStatus = "unavailable"
    elif any(r.count is None for r in outcome_reports if r is not None):
        qualifying_outcomes = None
        has_settle = any(r.settles_on is not None for r in outcome_reports if r is not None)
        outcome_status = "pending" if has_settle else "unavailable"
    else:
        qualifying_outcomes = sum(int(r.count) for r in outcome_reports if r is not None and r.count is not None)
        outcome_status = "confirmed"

    # Aggregate secondary metric counts across all deliveries in the group.
    sec_reports = [secondary_by_delivery.get(d.delivery_id) for d in deliveries]
    sec_report_ids = tuple(r.report_id for r in sec_reports if r is not None)
    pending_dates = [
        r.settles_on.isoformat()
        for r in sec_reports
        if r is not None and r.numerator is None and r.settles_on is not None
    ]
    pending_settles_on = max(pending_dates) if pending_dates else None

    if not deliveries or any(r is None for r in sec_reports):
        sec_num: int | None = None
        sec_den: int | None = None
        sec_rate: float | None = None
        sec_status: MetricStatus = "unavailable"
    elif any(r.numerator is None or r.denominator is None for r in sec_reports if r is not None):
        sec_num = None
        den_vals = [int(r.denominator) for r in sec_reports if r is not None and r.denominator is not None]
        sec_den = sum(den_vals) if len(den_vals) == len(sec_reports) else None
        sec_rate = None
        sec_status = "pending" if pending_dates else "unavailable"
    else:
        sec_num = sum(int(r.numerator) for r in sec_reports if r is not None and r.numerator is not None)
        sec_den = sum(int(r.denominator) for r in sec_reports if r is not None and r.denominator is not None)
        if sec_den <= 0:
            sec_rate = None
            sec_status = "unavailable"
        else:
            sec_rate = round((sec_num * 100.0) / sec_den, 2)
            sec_status = "confirmed"

    return PooledDeliveryStats(
        delivery_ids=delivery_ids,
        spend_usd=spend_usd,
        impressions=impressions,
        clicks=clicks,
        qualifying_outcomes=qualifying_outcomes,
        outcome_status=outcome_status,
        outcome_report_ids=outcome_report_ids,
        secondary_numerator=sec_num,
        secondary_denominator=sec_den,
        secondary_rate_pct=sec_rate,
        secondary_status=sec_status,
        secondary_report_ids=sec_report_ids,
        pending_settles_on=pending_settles_on,
    )


def evaluate_delivery_group(
    ad_id: str,
    scope: CaseScope,
    deliveries: list[DeliveryRecord],
    bundle: CaseEvidenceBundle,
    outcome_by_delivery: dict[str, OutcomeReport],
    secondary_by_delivery: dict[str, SecondaryReport],
    unit_value_override: dict[str, float] | None = None,
) -> EvaluatedPlacement:
    """Compute primary and secondary DecisionMetricItem for one (ad_id, scope) group."""
    req = bundle.request
    pooled = pool_deliveries(deliveries, outcome_by_delivery, secondary_by_delivery)

    # Primary metric calculation based on requested objective.
    primary_value: float | int | None = None
    primary_status: MetricStatus = pooled.outcome_status
    primary_per_dollar: float | None = None

    if req.objective == "cost_per_outcome":
        unit = "USD"
        if pooled.outcome_status == "confirmed" and pooled.qualifying_outcomes is not None:
            if pooled.qualifying_outcomes <= 0:
                primary_value = None
                primary_status = "unavailable"
            else:
                primary_value = round(pooled.spend_usd / pooled.qualifying_outcomes, 2)
                primary_status = "confirmed"
                if pooled.spend_usd > 0:
                    primary_per_dollar = pooled.qualifying_outcomes / pooled.spend_usd
    elif req.objective == "max_confirmed_outcomes":
        unit = "count"
        if pooled.outcome_status == "confirmed" and pooled.qualifying_outcomes is not None:
            primary_value = int(pooled.qualifying_outcomes)
            primary_status = "confirmed"
            if pooled.spend_usd > 0:
                primary_per_dollar = pooled.qualifying_outcomes / pooled.spend_usd
    elif req.objective == "net_value":
        unit = "USD"
        unit_val = (
            unit_value_override[ad_id]
            if unit_value_override and ad_id in unit_value_override
            else req.outcome_value_usd
        )
        incentive = float(req.incentive_cost_usd or 0.0)
        if unit_val is None:
            primary_value = None
            primary_status = "unavailable"
        elif pooled.outcome_status == "confirmed" and pooled.qualifying_outcomes is not None:
            raw_net = pooled.qualifying_outcomes * (float(unit_val) - incentive) - pooled.spend_usd
            primary_value = round(raw_net, 2)
            primary_status = "confirmed"
            if pooled.spend_usd > 0:
                primary_per_dollar = raw_net / pooled.spend_usd
    else:
        raise ValueError(f"Unsupported objective: {req.objective}")

    # Secondary limit evaluation.
    if (
        pooled.secondary_status == "confirmed"
        and pooled.secondary_numerator is not None
        and pooled.secondary_denominator is not None
        and pooled.secondary_denominator > 0
    ):
        meets_limit: bool | None = evaluate_secondary_operator(
            pooled.secondary_numerator,
            pooled.secondary_denominator,
            req.secondary_operator,
            req.secondary_limit_pct,
        )
    else:
        meets_limit = None

    limit_num: float | int = (
        int(req.secondary_limit_pct)
        if float(req.secondary_limit_pct).is_integer()
        else req.secondary_limit_pct
    )

    sec_kwargs: dict[str, object] = {
        "name": req.secondary_metric,
        "value": pooled.secondary_rate_pct,
        "unit": "percent",
        "status": pooled.secondary_status,
        "operator": req.secondary_operator,
        "limit": limit_num,
        "meets_limit": meets_limit,
    }
    if pooled.secondary_numerator is not None:
        sec_kwargs["numerator"] = pooled.secondary_numerator
    if pooled.secondary_denominator is not None:
        sec_kwargs["denominator"] = pooled.secondary_denominator

    dm_kwargs: dict[str, object] = {
        "ad_variant_id": ad_id,
        "scope": ScopeRef(scope_id=scope.scope_id),
        "primary": PrimaryMetricEntry(
            name=req.objective,
            value=primary_value,
            unit=unit,
            status=primary_status,
        ),
        "secondary": SecondaryMetricEntry(**sec_kwargs),
        "spend_usd": round(pooled.spend_usd, 2),
    }
    if pooled.qualifying_outcomes is not None:
        dm_kwargs["qualifying_outcomes"] = pooled.qualifying_outcomes

    decision_metric = DecisionMetricItem(**dm_kwargs)
    evidence_ids = (
        (scope.scope_id,)
        + pooled.delivery_ids
        + pooled.outcome_report_ids
        + pooled.secondary_report_ids
    )
    return EvaluatedPlacement(
        ad_variant_id=ad_id,
        scope=scope,
        pooled=pooled,
        decision_metric=decision_metric,
        primary_per_dollar=primary_per_dollar,
        evidence_ids=evidence_ids,
    )


def compute_case_metrics(
    bundle: CaseEvidenceBundle,
    include_ineligible_scopes: bool = False,
    unit_value_override: dict[str, float] | None = None,
) -> list[EvaluatedPlacement]:
    """Compute cutoff-filtered primary and secondary metrics for every (ad_id, scope_id) pair."""
    req = bundle.request
    scope_by_id = {s.scope_id: s for s in bundle.client_scopes}

    outcome_by_delivery = {
        r.delivery_id: r
        for r in bundle.outcome_reports
        if r.event == req.success_event and r.stage == "outcome"
    }
    secondary_by_delivery = {
        r.delivery_id: r
        for r in bundle.secondary_reports
        if r.metric == req.secondary_metric
    }

    grouped: dict[tuple[str, str], list[DeliveryRecord]] = {}
    for d in bundle.deliveries:
        scope = scope_by_id.get(d.scope_id)
        if scope is None:
            continue
        if not include_ineligible_scopes and not scope.eligible:
            continue
        grouped.setdefault((d.ad_id, d.scope_id), []).append(d)

    results: list[EvaluatedPlacement] = []
    for (ad_id, scope_id) in sorted(grouped.keys(), key=lambda x: (x[1], x[0])):
        deliveries = grouped[(ad_id, scope_id)]
        results.append(
            evaluate_delivery_group(
                ad_id=ad_id,
                scope=scope_by_id[scope_id],
                deliveries=deliveries,
                bundle=bundle,
                outcome_by_delivery=outcome_by_delivery,
                secondary_by_delivery=secondary_by_delivery,
                unit_value_override=unit_value_override,
            )
        )
    return results
