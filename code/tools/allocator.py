"""Constrained budget allocator respecting eligibility, scope/ad caps, and secondary limits."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from code.models.schemas import (
    AdLimit,
    AllocationItem,
    CaseEvidenceBundle,
    DecisionMetricItem,
    PrimaryMetricEntry,
    ScopeRef,
)
from code.tools.metrics_engine import EvaluatedPlacement


def _clean_usd(value: float) -> float | int:
    rounded = round(value, 2)
    return int(rounded) if rounded.is_integer() else rounded


@dataclass(frozen=True)
class AllocationDecisionReason:
    """Audit trail explaining why each placement was funded or excluded."""

    ad_variant_id: str
    scope_id: str
    status: str  # "funded", "excluded_ineligible_scope", "excluded_secondary_fail", "excluded_pending", "excluded_capped", "excluded_negative_value", "excluded_unranked"
    allocated_usd: float | int = 0
    detail: str = ""
    evidence_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class AllocationResult:
    """Final budget allocation output and supporting audit trail."""

    allocations: list[AllocationItem]
    unallocated_budget_usd: float | int
    evidence_ids: tuple[str, ...] = ()
    reasons: list[AllocationDecisionReason] = field(default_factory=list)


def _rank_key(item: EvaluatedPlacement, objective: str) -> tuple:
    """Deterministic ranking key (smaller sorts first) aligned with request objective."""
    dm = item.decision_metric
    spend = item.pooled.spend_usd
    outcomes = item.pooled.qualifying_outcomes or 0
    per_dollar = item.primary_per_dollar if item.primary_per_dollar is not None else -1.0

    if objective == "cost_per_outcome":
        exact_cpo = (spend / outcomes) if outcomes > 0 else float("inf")
        return (exact_cpo, -outcomes, item.scope.scope_id, item.ad_variant_id)
    if objective == "max_confirmed_outcomes":
        return (-per_dollar, -outcomes, spend, item.scope.scope_id, item.ad_variant_id)
    if objective == "net_value":
        net_val = float(dm.primary.value or 0.0)
        return (-per_dollar, -net_val, item.scope.scope_id, item.ad_variant_id)
    raise ValueError(f"Unsupported objective: {objective}")


def _effective_ad_cap(limit: AdLimit | None) -> float | None:
    """Return the USD spend cap from an active AdLimit, respecting zero remaining capacity."""
    if limit is None:
        return None
    if limit.remaining_capacity is not None and limit.remaining_capacity <= 0:
        return 0.0
    if limit.max_spend_usd is not None:
        return float(limit.max_spend_usd)
    return None


def allocate_budget(
    bundle: CaseEvidenceBundle,
    placements: list[EvaluatedPlacement],
    hold_rollout: bool = False,
) -> AllocationResult:
    """Allocate request budget greedily across eligible, compliant placements within all caps."""
    req = bundle.request
    total_budget = float(req.budget_usd)

    if total_budget <= 0 or hold_rollout:
        return AllocationResult(
            allocations=[],
            unallocated_budget_usd=_clean_usd(total_budget),
            evidence_ids=(req.case_id,),
            reasons=[],
        )

    ad_source_by_id = {ad.ad_id: ad.ad_source for ad in bundle.ads}
    limit_by_pair: dict[tuple[str, str], AdLimit] = {
        (lim.scope_id, lim.ad_id): lim for lim in bundle.active_ad_limits
    }
    scope_remaining: dict[str, float] = {}
    for sc in bundle.client_scopes:
        if sc.eligible:
            scope_remaining[sc.scope_id] = (
                float(sc.max_spend_usd) if sc.max_spend_usd is not None else float("inf")
            )

    eligible_candidates: list[EvaluatedPlacement] = []
    reasons: list[AllocationDecisionReason] = []
    used_evidence: list[str] = [req.case_id]

    for p in placements:
        sid = p.scope.scope_id
        aid = p.ad_variant_id

        if ad_source_by_id.get(aid, "campaign") != "campaign":
            reasons.append(
                AllocationDecisionReason(
                    ad_variant_id=aid,
                    scope_id=sid,
                    status="excluded_peer_ad",
                    detail="Peer ads cannot receive client budget.",
                )
            )
            continue

        if not p.scope.eligible:
            reasons.append(
                AllocationDecisionReason(
                    ad_variant_id=aid,
                    scope_id=sid,
                    status="excluded_ineligible_scope",
                    detail=f"Scope {sid} is not eligible.",
                    evidence_ids=(sid,),
                )
            )
            continue

        if p.decision_metric.secondary.status != "confirmed":
            reasons.append(
                AllocationDecisionReason(
                    ad_variant_id=aid,
                    scope_id=sid,
                    status="excluded_pending",
                    detail=f"Secondary metric status is {p.decision_metric.secondary.status}.",
                    evidence_ids=p.pooled.secondary_report_ids,
                )
            )
            continue

        if p.decision_metric.secondary.meets_limit is not True:
            reasons.append(
                AllocationDecisionReason(
                    ad_variant_id=aid,
                    scope_id=sid,
                    status="excluded_secondary_fail",
                    detail=(
                        f"Secondary metric {p.decision_metric.secondary.value}% "
                        f"failed {req.secondary_operator} {req.secondary_limit_pct}%."
                    ),
                    evidence_ids=p.pooled.secondary_report_ids,
                )
            )
            continue

        if p.decision_metric.primary.status != "confirmed" or p.decision_metric.primary.value is None:
            reasons.append(
                AllocationDecisionReason(
                    ad_variant_id=aid,
                    scope_id=sid,
                    status="excluded_pending",
                    detail=f"Primary metric status is {p.decision_metric.primary.status}.",
                    evidence_ids=p.pooled.outcome_report_ids,
                )
            )
            continue

        if req.objective == "net_value" and float(p.decision_metric.primary.value) <= 0:
            reasons.append(
                AllocationDecisionReason(
                    ad_variant_id=aid,
                    scope_id=sid,
                    status="excluded_negative_value",
                    detail=f"Net value {p.decision_metric.primary.value} is not positive.",
                    evidence_ids=p.evidence_ids,
                )
            )
            continue

        eligible_candidates.append(p)

    # Sort compliant placements by the requested objective.
    sorted_candidates = sorted(eligible_candidates, key=lambda item: _rank_key(item, req.objective))

    remaining_budget = total_budget
    allocations: list[AllocationItem] = []

    for p in sorted_candidates:
        sid = p.scope.scope_id
        aid = p.ad_variant_id
        sc_cap = scope_remaining.get(sid, 0.0)
        lim = limit_by_pair.get((sid, aid))
        ad_cap = _effective_ad_cap(lim)

        if sc_cap <= 0 or (ad_cap is not None and ad_cap <= 0):
            ev = ((lim.limit_id,) if lim else ()) + (sid,)
            reasons.append(
                AllocationDecisionReason(
                    ad_variant_id=aid,
                    scope_id=sid,
                    status="excluded_capped",
                    detail="Scope or ad-level spend cap is zero or already exhausted.",
                    evidence_ids=ev,
                )
            )
            continue

        if remaining_budget <= 0:
            reasons.append(
                AllocationDecisionReason(
                    ad_variant_id=aid,
                    scope_id=sid,
                    status="excluded_budget_exhausted",
                    detail="Request budget exhausted by higher-ranked placements.",
                )
            )
            continue

        cap_candidates = [remaining_budget, sc_cap]
        if ad_cap is not None:
            cap_candidates.append(ad_cap)
        alloc_amt = min(cap_candidates)

        if alloc_amt <= 0:
            continue

        clean_amt = _clean_usd(alloc_amt)
        allocations.append(
            AllocationItem(
                ad_variant_id=aid,
                scope=ScopeRef(scope_id=sid),
                allocation_usd=clean_amt,
            )
        )
        remaining_budget = max(0.0, remaining_budget - float(clean_amt))
        if sc_cap != float("inf"):
            scope_remaining[sid] = max(0.0, sc_cap - float(clean_amt))

        ev_list = list(p.evidence_ids)
        if lim is not None:
            ev_list.append(lim.limit_id)
        used_evidence.extend(ev_list)
        reasons.append(
            AllocationDecisionReason(
                ad_variant_id=aid,
                scope_id=sid,
                status="funded",
                allocated_usd=clean_amt,
                detail=f"Allocated ${clean_amt} based on {req.objective}.",
                evidence_ids=tuple(ev_list),
            )
        )

    # Preserve unique evidence IDs in order.
    deduped_evidence = tuple(dict.fromkeys(used_evidence))
    return AllocationResult(
        allocations=allocations,
        unallocated_budget_usd=_clean_usd(remaining_budget),
        evidence_ids=deduped_evidence,
        reasons=reasons,
    )


def project_full_budget_alternatives(
    bundle: CaseEvidenceBundle,
    placements: list[EvaluatedPlacement],
    unit_value_override: dict[str, float] | None = None,
) -> tuple[AllocationResult, list[EvaluatedPlacement]]:
    """Evaluate mutually exclusive full-budget reservation alternatives (e.g., floor(price * out/spend))."""
    req = bundle.request
    total_budget = float(req.budget_usd)
    incentive = float(req.incentive_cost_usd or 0.0)
    ad_source_by_id = {ad.ad_id: ad.ad_source for ad in bundle.ads}
    limit_by_pair: dict[tuple[str, str], AdLimit] = {
        (lim.scope_id, lim.ad_id): lim for lim in bundle.active_ad_limits
    }

    projected_placements: list[EvaluatedPlacement] = []
    best_candidate: tuple[float, int, str, str, float, EvaluatedPlacement, AdLimit | None] | None = None
    reasons: list[AllocationDecisionReason] = []

    for p in placements:
        sid = p.scope.scope_id
        aid = p.ad_variant_id
        if ad_source_by_id.get(aid, "campaign") != "campaign" or not p.scope.eligible:
            continue

        lim = limit_by_pair.get((sid, aid))
        sc_cap = float(p.scope.max_spend_usd) if p.scope.max_spend_usd is not None else total_budget
        ad_cap = _effective_ad_cap(lim)
        cap_parts = [total_budget, sc_cap]
        if ad_cap is not None:
            cap_parts.append(ad_cap)
        reservation_price = min(cap_parts)

        unit_val = (
            unit_value_override[aid]
            if unit_value_override and aid in unit_value_override
            else req.outcome_value_usd
        )
        hist_spend = p.pooled.spend_usd
        hist_out = p.pooled.qualifying_outcomes

        if (
            unit_val is not None
            and hist_out is not None
            and hist_spend > 0
            and reservation_price > 0
        ):
            proj_out = math.floor(reservation_price * (hist_out / hist_spend))
            proj_net = round(proj_out * (float(unit_val) - incentive) - reservation_price, 2)
            dm = DecisionMetricItem(
                ad_variant_id=aid,
                scope=ScopeRef(scope_id=sid),
                primary=PrimaryMetricEntry(
                    name=req.objective,
                    value=proj_net,
                    unit="USD",
                    status="projected",
                ),
                secondary=p.decision_metric.secondary,
                spend_usd=round(reservation_price, 2),
                qualifying_outcomes=proj_out,
            )
            proj_ep = EvaluatedPlacement(
                ad_variant_id=aid,
                scope=p.scope,
                pooled=p.pooled,
                decision_metric=dm,
                primary_per_dollar=proj_net / reservation_price,
                evidence_ids=p.evidence_ids + ((lim.limit_id,) if lim else ()),
            )
            projected_placements.append(proj_ep)

            if p.decision_metric.secondary.status == "confirmed" and p.decision_metric.secondary.meets_limit is True:
                if proj_net > 0:
                    key = (proj_net, proj_out, sid, aid)
                    if best_candidate is None or (key[0], key[1]) > (best_candidate[0], best_candidate[1]):
                        best_candidate = (proj_net, proj_out, sid, aid, reservation_price, proj_ep, lim)
                else:
                    reasons.append(
                        AllocationDecisionReason(
                            ad_variant_id=aid,
                            scope_id=sid,
                            status="excluded_negative_value",
                            detail=f"Projected net value ${proj_net} <= 0.",
                            evidence_ids=proj_ep.evidence_ids,
                        )
                    )
        else:
            projected_placements.append(p)

    if best_candidate is None:
        return (
            AllocationResult(
                allocations=[],
                unallocated_budget_usd=_clean_usd(total_budget),
                evidence_ids=(req.case_id,),
                reasons=reasons,
            ),
            projected_placements,
        )

    proj_net, _, sid, aid, res_price, proj_ep, lim = best_candidate
    clean_amt = _clean_usd(res_price)
    unalloc = _clean_usd(max(0.0, total_budget - float(clean_amt)))
    reasons.append(
        AllocationDecisionReason(
            ad_variant_id=aid,
            scope_id=sid,
            status="funded",
            allocated_usd=clean_amt,
            detail=f"Selected mutually exclusive full-budget reservation (${clean_amt}) with projected net value ${proj_net}.",
            evidence_ids=proj_ep.evidence_ids,
        )
    )
    return (
        AllocationResult(
            allocations=[AllocationItem(ad_variant_id=aid, scope=ScopeRef(scope_id=sid), allocation_usd=clean_amt)],
            unallocated_budget_usd=unalloc,
            evidence_ids=tuple(dict.fromkeys((req.case_id,) + proj_ep.evidence_ids)),
            reasons=reasons,
        ),
        projected_placements,
    )
