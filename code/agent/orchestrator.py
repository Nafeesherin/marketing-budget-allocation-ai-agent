"""Gemini Agent Orchestrator coordinating cutoff data, deterministic tools, and synthesis."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from code.agent.gemini_client import GeminiAPIError, GeminiClient, UsageTracker
from code.agent.prompts import SYNTHESIS_SYSTEM_PROMPT, build_synthesis_user_prompt
from code.config import TRACES_DIR, redact_secrets
from code.data.cutoff_queries import CutoffRepository
from code.data.store import DatasetStore
from code.models.schemas import (
    CampaignPlanRow,
    CaseEvidenceBundle,
    ComparisonItem,
    CreativeRecommendationItem,
    EvidenceRefItem,
    MarketingRequest,
)
from code.tools.ab_analyzer import (
    AnalyzedABComparison,
    analyze_ab_tests,
    build_proposed_comparison,
    detect_test_request,
    evaluate_test_feasibility,
    suggest_ab_test_proposal,
)
from code.tools.allocator import (
    AllocationResult,
    allocate_budget,
    project_full_budget_alternatives,
)
from code.tools.creative_inspector import CaseCreativeContext, CreativeInspector
from code.tools.metrics_engine import EvaluatedPlacement, compute_case_metrics


@dataclass(frozen=True)
class QuestionRequirements:
    """Structured constraints and special flags extracted from request question and ad_limits."""

    unit_value_overrides: dict[str, float] = field(default_factory=dict)
    mutually_exclusive_full_budget: bool = False
    hold_rollout: bool = False
    test_cost_usd: float | None = None
    expected_test_settle_date: date | None = None
    test_deadline: date | None = None
    needs_creative_inspection: bool = False
    needs_peer_comparison: bool = False
    needs_ab_proposal: bool = False


@dataclass(frozen=True)
class OrchestratedCaseResult:
    """Complete output plan and execution trace for one marketing request."""

    plan: CampaignPlanRow
    requirements: QuestionRequirements
    used_gemini_synthesis: bool
    creative_context: CaseCreativeContext
    trace: dict[str, Any]


def _parse_month_day(text: str, default_year: int) -> date | None:
    m = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    dt = datetime.strptime(f"{m.group(1)} {m.group(2)} {default_year}", "%B %d %Y").date()
    return dt


def _word_to_int(token: str) -> int | None:
    mapping = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    }
    low = token.lower()
    if low in mapping:
        return mapping[low]
    return int(low) if low.isdigit() else None


def extract_question_requirements(bundle: CaseEvidenceBundle) -> QuestionRequirements:
    """Deterministically extract overrides, special allocation modes, test quotes, and triggers."""
    req = bundle.request
    q = req.question
    q_low = q.lower()

    # 1. Unit-value overrides from active ad_limits and/or effective question clauses.
    unit_overrides: dict[str, float] = {}
    for lim in bundle.active_ad_limits:
        m_lim = re.search(
            r"contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying",
            lim.reason,
            flags=re.IGNORECASE,
        )
        if m_lim:
            unit_overrides[lim.ad_id] = float(m_lim.group(1))

    # Check question-embedded contribution terms with effective date check against as_of.
    eff_match = re.search(r"effective\s+on\s+(\d{4}-\d{2}-\d{2})", q_low)
    terms_active = True
    if eff_match:
        eff_date = date.fromisoformat(eff_match.group(1))
        terms_active = eff_date <= req.as_of
    if terms_active:
        for m_ad in re.finditer(
            r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)",
            q,
            flags=re.IGNORECASE,
        ):
            unit_overrides[m_ad.group(2)] = float(m_ad.group(1))

    # 2. Mutually exclusive full-budget alternative mode.
    mutually_exclusive = (
        "full-budget alternatives" in q_low
        or ("use at most one" in q_low and "reservation price" in q_low)
    )

    # 3. Hold rollout mode (zero budget or explicit hold without booking).
    hold_rollout = req.budget_usd <= 0 or (
        "hold the rollout" in q_low and "book" not in q_low
    )

    # 4. Test cost and schedule parsing across question + active_ad_limits.
    combined_quote_text = q + "\n" + "\n".join(lim.reason for lim in bundle.active_ad_limits)
    test_cost_usd: float | None = None

    arm_cost: float | None = None
    for pat in (
        r"\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+)?(?:for\s+each|per[\s-])arm",
        r"media\s+floor\s+is\s+\$(\d+(?:\.\d+)?)\s+for\s+each\s+arm",
    ):
        m_arm = re.search(pat, combined_quote_text, flags=re.IGNORECASE)
        if m_arm:
            arm_cost = float(m_arm.group(1))
            break

    setup_fee = 0.0
    for pat in (
        r"one-time\s+\$(\d+(?:\.\d+)?)\s+setup\s+fee",
        r"setup\s+is\s+\$(\d+(?:\.\d+)?)\s+once",
    ):
        m_fee = re.search(pat, combined_quote_text, flags=re.IGNORECASE)
        if m_fee:
            setup_fee = float(m_fee.group(1))
            break

    if arm_cost is not None:
        test_cost_usd = round(arm_cost * 2 + setup_fee, 2)
        if test_cost_usd.is_integer():
            test_cost_usd = int(test_cost_usd)  # type: ignore[assignment]

    # Test deadline & expected settle date if slot/reporting cadence is given.
    test_deadline: date | None = None
    m_by = re.search(
        r"report\s+by\s+((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2})",
        q,
        flags=re.IGNORECASE,
    )
    if m_by:
        test_deadline = _parse_month_day(m_by.group(1), req.as_of.year)

    expected_settle_date: date | None = None
    m_slot = re.search(
        r"test\s+slot\s+is\s+((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2})",
        combined_quote_text,
        flags=re.IGNORECASE,
    )
    m_recip = re.search(r"book\s+(\d+)\s+distinct\s+eligible", combined_quote_text, flags=re.IGNORECASE)
    m_daily = re.search(r"(\d+)\s+assigned\s+per\s+arm\s+per\s+day", combined_quote_text, flags=re.IGNORECASE)
    m_rev = re.search(
        r"allow\s+(\w+)\s+days?\s+after\s+delivery",
        combined_quote_text,
        flags=re.IGNORECASE,
    )
    if m_slot and m_recip and m_daily and m_rev:
        slot_date = _parse_month_day(m_slot.group(1), req.as_of.year)
        rev_days = _word_to_int(m_rev.group(1))
        if slot_date and rev_days is not None and int(m_daily.group(1)) > 0:
            delivery_days = math.ceil(int(m_recip.group(1)) / int(m_daily.group(1)))
            expected_settle_date = slot_date + timedelta(days=delivery_days + rev_days)

    # 5. Creative, peer, and A/B test triggers.
    creative_markers = (
        "video", "image", "still", "opening", "shot", "frame", "scene", "copy",
        "caption", "headline", "creative", "cta", "timestamp", "crop", "cup",
        "text-only", "sentence", "message", "brief", "opener",
    )
    needs_creative = bool(bundle.video_segment_metrics) or detect_test_request(q) or any(
        m in q_low for m in creative_markers
    )
    peer_brands = {ad.brand.lower() for ad in bundle.ads if ad.ad_source == "peer"}
    needs_peer = bool(peer_brands) and (
        any(w in q_low for w in ("peer", "competitor", "similar"))
        or any(b in q_low for b in peer_brands)
    )

    return QuestionRequirements(
        unit_value_overrides=unit_overrides,
        mutually_exclusive_full_budget=mutually_exclusive,
        hold_rollout=hold_rollout,
        test_cost_usd=test_cost_usd,
        expected_test_settle_date=expected_settle_date,
        test_deadline=test_deadline,
        needs_creative_inspection=needs_creative,
        needs_peer_comparison=needs_peer,
        needs_ab_proposal=detect_test_request(q),
    )


def _allowed_source_ids(bundle: CaseEvidenceBundle) -> set[str]:
    """Collect every valid cutoff-compliant source_id for verification."""
    ids: set[str] = {bundle.request.case_id, bundle.brief.campaign_id}
    ids.update(s.scope_id for s in bundle.client_scopes)
    ids.update(s.scope_id for s in bundle.peer_scopes)
    ids.update(a.ad_id for a in bundle.ads)
    ids.update(d.delivery_id for d in bundle.deliveries + bundle.peer_deliveries)
    ids.update(lim.limit_id for lim in bundle.active_ad_limits + bundle.future_ad_limits)
    ids.update(o.report_id for o in bundle.outcome_reports)
    ids.update(s.report_id for s in bundle.secondary_reports)
    ids.update(ab.comparison_id for ab in bundle.ab_test_rows)
    ids.update(v.segment_report_id for v in bundle.video_segment_metrics)
    return ids


def _deterministic_evidence_refs(
    bundle: CaseEvidenceBundle,
    placements: list[EvaluatedPlacement],
    alloc_res: AllocationResult,
    analyzed_ab: list[AnalyzedABComparison],
    creative_ctx: CaseCreativeContext,
) -> list[EvidenceRefItem]:
    """Assemble grounded evidence references directly from database records."""
    req = bundle.request
    refs: dict[str, str] = {}

    refs[req.case_id] = (
        f"Objective {req.objective}, budget ${req.budget_usd:g}, cutoff {req.as_of.isoformat()}, "
        f"secondary limit {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
    )

    for ab in analyzed_ab:
        refs[ab.comparison_id] = ab.comparison_item.finding or "Completed A/B comparison."

    for sc in bundle.client_scopes:
        if sc.eligible:
            cap_str = f"Spend cap ${sc.max_spend_usd:g}." if sc.max_spend_usd is not None else "No spend cap."
            refs[sc.scope_id] = f"Eligible scope in {sc.region or sc.country} ({sc.platform}). {cap_str}"
        else:
            refs[sc.scope_id] = f"Ineligible scope in {sc.region or sc.country}; excluded from booking."

    for lim in bundle.active_ad_limits:
        refs[lim.limit_id] = lim.reason

    for p in placements:
        for r_id in p.pooled.outcome_report_ids:
            refs[r_id] = (
                f"{p.ad_variant_id} in {p.scope.region or p.scope.country}: "
                f"{p.pooled.qualifying_outcomes} qualifying outcomes."
            )
        for s_id in p.pooled.secondary_report_ids:
            if p.pooled.secondary_status == "confirmed":
                refs[s_id] = (
                    f"{p.ad_variant_id} secondary metric: {p.pooled.secondary_numerator}/"
                    f"{p.pooled.secondary_denominator} ({p.pooled.secondary_rate_pct}%)."
                )
            else:
                settle = p.pooled.pending_settles_on or "after cutoff"
                refs[s_id] = f"{p.ad_variant_id} secondary metric is pending (settles {settle})."

    for h in creative_ctx.video_highlights:
        if h.cta_clicks > 0:
            refs[h.segment_report_id] = (
                f"{h.ad_id} video segment {h.timestamp_range}: {h.cta_clicks} CTA clicks "
                f"across {h.playbacks_at_start} starts ({h.cta_rate_per_100}%)."
            )

    for a in alloc_res.allocations:
        for d in bundle.deliveries:
            if d.ad_id == a.ad_variant_id and d.scope_id == a.scope.scope_id:
                refs[d.delivery_id] = (
                    f"{d.ad_id} delivered on {d.delivery_date.isoformat()}: "
                    f"${d.spend_usd:g} spent, {d.impressions} impressions, {d.clicks} clicks."
                )

    return [EvidenceRefItem(source_id=k, detail=v) for k, v in refs.items()]


def _deterministic_creative_recs(
    bundle: CaseEvidenceBundle,
    creative_ctx: CaseCreativeContext,
    needs_creative: bool,
) -> list[CreativeRecommendationItem]:
    """Generate conservative creative recommendations only from observed segments/assets."""
    if not needs_creative:
        return []

    recs: list[CreativeRecommendationItem] = []
    if creative_ctx.video_highlights:
        later = [h for h in creative_ctx.video_highlights if h.cta_clicks > 0]
        if later:
            peak = max(later, key=lambda h: (h.cta_rate_per_100, h.cta_clicks))
            obs = next((o for o in creative_ctx.observations if o.ad_id == peak.ad_id), None)
            visual_note = (
                f" Observed scene: {obs.summary}"
                if obs and obs.status in ("inspected", "cached") and obs.summary
                else ""
            )
            recs.append(
                CreativeRecommendationItem(
                    ad_variant_id=peak.ad_id,
                    element="video opening",
                    reference=peak.timestamp_range,
                    proposed_change=(
                        f"Test moving segment {peak.timestamp_range} to the opening scene.{visual_note}"
                    ).strip(),
                    reason=(
                        f"Segment {peak.timestamp_range} generated {peak.cta_clicks} CTA clicks "
                        f"from {peak.playbacks_at_start} starts ({peak.cta_rate_per_100}%)."
                    ),
                    source_id=peak.segment_report_id,
                )
            )
    return recs


def _deterministic_rationale(
    bundle: CaseEvidenceBundle,
    placements: list[EvaluatedPlacement],
    alloc_res: AllocationResult,
    analyzed_ab: list[AnalyzedABComparison],
    proposed_comp: ComparisonItem | None,
) -> str:
    req = bundle.request
    parts: list[str] = []
    if alloc_res.allocations:
        alloc_desc = ", ".join(
            f"${a.allocation_usd} to {a.ad_variant_id} ({a.scope.scope_id})"
            for a in alloc_res.allocations
        )
        parts.append(f"Allocate {alloc_desc}, leaving ${alloc_res.unallocated_budget_usd} unallocated.")
    else:
        parts.append(
            f"Leave ${alloc_res.unallocated_budget_usd} unallocated as of {req.as_of.isoformat()}."
        )

    pending = [p for p in placements if p.decision_metric.secondary.status == "pending"]
    if pending:
        parts.append(
            f"{len(pending)} placement(s) have pending {req.secondary_metric} reports settling after cutoff."
        )

    if analyzed_ab:
        parts.append(analyzed_ab[0].comparison_item.finding or "")

    if proposed_comp is not None:
        if proposed_comp.fits_budget is True:
            parts.append(
                f"Proposed test (${proposed_comp.estimated_cost_usd}) fits remaining ${proposed_comp.available_for_test_usd}."
            )
        elif proposed_comp.fits_budget is False:
            parts.append(
                f"Defer proposed test (${proposed_comp.estimated_cost_usd}) because only ${proposed_comp.available_for_test_usd} remains."
            )
        else:
            parts.append(proposed_comp.decision_rule or "")

    return " ".join(p for p in parts if p).strip()


class AgentOrchestrator:
    """End-to-end orchestrator combining cutoff retrieval, deterministic tools, and Gemini."""

    def __init__(
        self,
        store: DatasetStore,
        gemini_client: GeminiClient | None = None,
        inspector: CreativeInspector | None = None,
        traces_dir: Path | None = None,
    ) -> None:
        self.store = store
        self.repo = CutoffRepository(store)
        self.gemini = gemini_client
        self.inspector = inspector or CreativeInspector(gemini_client=gemini_client)
        self.traces_dir = traces_dir or TRACES_DIR

    @property
    def usage_tracker(self) -> UsageTracker | None:
        return self.gemini.tracker if self.gemini else None

    def run_case(
        self,
        request: MarketingRequest,
        *,
        use_gemini: bool = True,
        save_trace: bool = True,
    ) -> OrchestratedCaseResult:
        """Process one MarketingRequest from evidence retrieval to validated CampaignPlanRow."""
        bundle = self.repo.build_case_bundle(request)
        reqs = extract_question_requirements(bundle)

        placements = compute_case_metrics(
            bundle,
            unit_value_override=reqs.unit_value_overrides or None,
        )

        if reqs.mutually_exclusive_full_budget:
            alloc_res, placements = project_full_budget_alternatives(
                bundle,
                placements,
                unit_value_override=reqs.unit_value_overrides or None,
            )
        else:
            alloc_res = allocate_budget(bundle, placements, hold_rollout=reqs.hold_rollout)

        analyzed_ab = analyze_ab_tests(
            bundle,
            unit_value_override=reqs.unit_value_overrides or None,
        )

        creative_ctx = self.inspector.inspect_case_creatives(
            bundle,
            inspect_media=use_gemini and reqs.needs_creative_inspection,
            include_peer_ads=reqs.needs_peer_comparison,
        )

        _, fits_deadline = evaluate_test_feasibility(
            test_cost_usd=reqs.test_cost_usd,
            available_for_test_usd=float(alloc_res.unallocated_budget_usd),
            expected_settle_date=reqs.expected_test_settle_date,
            test_deadline=reqs.test_deadline,
        )
        proposed_comp = suggest_ab_test_proposal(
            bundle,
            placements,
            alloc_res.unallocated_budget_usd,
            test_cost_usd=reqs.test_cost_usd,
            fits_deadline=fits_deadline,
        )

        allowed_ids = _allowed_source_ids(bundle)
        fallback_evidence = _deterministic_evidence_refs(
            bundle, placements, alloc_res, analyzed_ab, creative_ctx
        )
        fallback_creative = _deterministic_creative_recs(
            bundle, creative_ctx, reqs.needs_creative_inspection
        )
        fallback_comps: list[ComparisonItem] = [a.comparison_item for a in analyzed_ab]
        if proposed_comp is not None:
            fallback_comps.append(proposed_comp)
        fallback_rationale = _deterministic_rationale(
            bundle, placements, alloc_res, analyzed_ab, proposed_comp
        )

        creative_recs = fallback_creative
        comparisons = fallback_comps
        evidence_refs = fallback_evidence
        rationale = fallback_rationale
        used_gemini_synthesis = False
        synthesis_error: str | None = None

        if use_gemini and self.gemini is not None and self.gemini.is_configured():
            try:
                synth = self._synthesize_with_gemini(
                    bundle=bundle,
                    reqs=reqs,
                    placements=placements,
                    alloc_res=alloc_res,
                    analyzed_ab=analyzed_ab,
                    proposed_comp=proposed_comp,
                    creative_ctx=creative_ctx,
                    allowed_ids=allowed_ids,
                )
                creative_recs, comparisons, evidence_refs, rationale = self._validate_synthesis(
                    synth=synth,
                    allowed_ids=allowed_ids,
                    analyzed_ab=analyzed_ab,
                    proposed_comp=proposed_comp,
                    fallback_creative=fallback_creative,
                    fallback_comps=fallback_comps,
                    fallback_evidence=fallback_evidence,
                    fallback_rationale=fallback_rationale,
                )
                used_gemini_synthesis = True
            except (GeminiAPIError, ValueError, TypeError, KeyError) as exc:
                synthesis_error = redact_secrets(str(exc))

        plan = CampaignPlanRow(
            case_id=request.case_id,
            allocations=alloc_res.allocations,
            unallocated_budget_usd=alloc_res.unallocated_budget_usd,
            decision_metrics=[p.decision_metric for p in placements],
            creative_recommendations=creative_recs,
            comparisons=comparisons,
            evidence_refs=evidence_refs,
            rationale=rationale,
        )
        if not plan.reconciles_with(request.budget_usd):
            raise ValueError(f"Budget reconciliation failed for {request.case_id}")

        trace_data: dict[str, Any] = {
            "case_id": request.case_id,
            "campaign_id": request.campaign_id,
            "as_of": request.as_of.isoformat(),
            "objective": request.objective,
            "used_gemini_synthesis": used_gemini_synthesis,
            "synthesis_error": synthesis_error,
            "requirements": {
                "unit_value_overrides": reqs.unit_value_overrides,
                "mutually_exclusive_full_budget": reqs.mutually_exclusive_full_budget,
                "hold_rollout": reqs.hold_rollout,
                "test_cost_usd": reqs.test_cost_usd,
                "expected_test_settle_date": (
                    reqs.expected_test_settle_date.isoformat()
                    if reqs.expected_test_settle_date
                    else None
                ),
                "test_deadline": reqs.test_deadline.isoformat() if reqs.test_deadline else None,
                "needs_creative_inspection": reqs.needs_creative_inspection,
                "needs_peer_comparison": reqs.needs_peer_comparison,
                "needs_ab_proposal": reqs.needs_ab_proposal,
            },
            "excluded_post_cutoff_ids": bundle.excluded_post_cutoff_ids,
            "creative_statuses": [
                {"ad_id": o.ad_id, "media_type": o.media_type, "status": o.status}
                for o in creative_ctx.observations
            ],
            "plan": plan.to_csv_dict(),
        }

        if save_trace:
            self.traces_dir.mkdir(parents=True, exist_ok=True)
            trace_file = self.traces_dir / f"{request.case_id}.json"
            trace_file.write_text(
                redact_secrets(json.dumps(trace_data, indent=2, ensure_ascii=False)),
                encoding="utf-8",
            )

        return OrchestratedCaseResult(
            plan=plan,
            requirements=reqs,
            used_gemini_synthesis=used_gemini_synthesis,
            creative_context=creative_ctx,
            trace=trace_data,
        )

    def _synthesize_with_gemini(
        self,
        *,
        bundle: CaseEvidenceBundle,
        reqs: QuestionRequirements,
        placements: list[EvaluatedPlacement],
        alloc_res: AllocationResult,
        analyzed_ab: list[AnalyzedABComparison],
        proposed_comp: ComparisonItem | None,
        creative_ctx: CaseCreativeContext,
        allowed_ids: set[str],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "request": bundle.request.model_dump(mode="json"),
            "brief_summary": {
                "campaign_id": bundle.brief.campaign_id,
                "title": bundle.brief.title,
                "primary_metric": bundle.brief.primary_metric_text,
                "qualifying_outcome": bundle.brief.qualifying_outcome_text,
            },
            "client_scopes": [s.model_dump(mode="json") for s in bundle.client_scopes],
            "active_ad_limits": [l.model_dump(mode="json") for l in bundle.active_ad_limits],
            "deterministic_metrics": [
                p.decision_metric.model_dump(mode="json", exclude_unset=True)
                for p in placements
            ],
            "deterministic_allocations": [
                a.model_dump(mode="json") for a in alloc_res.allocations
            ],
            "unallocated_budget_usd": alloc_res.unallocated_budget_usd,
            "analyzed_ab_tests": [
                {
                    "comparison_id": a.comparison_id,
                    "is_confounded": a.is_confounded,
                    "comparison_item": a.comparison_item.model_dump(mode="json", exclude_unset=True),
                    "arms": [vars(arm) for arm in a.arms],
                }
                for a in analyzed_ab
            ],
            "proposed_test_baseline": (
                proposed_comp.model_dump(mode="json", exclude_unset=True)
                if proposed_comp is not None
                else None
            ),
            "creative_observations": [
                {
                    "ad_id": o.ad_id,
                    "ad_source": o.ad_source,
                    "brand": o.brand,
                    "media_type": o.media_type,
                    "status": o.status,
                    "ad_copy": o.ad_copy,
                    "cta": o.cta,
                    "summary": o.summary,
                    "opening_scene": o.opening_scene,
                    "objects_and_scenes": o.objects_and_scenes,
                    "on_screen_text": o.on_screen_text,
                    "key_timestamps": o.key_timestamps,
                    "potential_issues_or_hooks": o.potential_issues_or_hooks,
                }
                for o in creative_ctx.observations
            ],
            "video_segment_highlights": [vars(h) for h in creative_ctx.video_highlights],
            "allowed_source_ids": sorted(allowed_ids),
        }

        resp = self.gemini.generate_json(  # type: ignore[union-attr]
            system_prompt=SYNTHESIS_SYSTEM_PROMPT,
            user_prompt=build_synthesis_user_prompt(payload),
            case_id=bundle.request.case_id,
            call_type="plan_synthesis",
        )
        if not isinstance(resp.parsed_json, dict):
            raise ValueError("Gemini synthesis response was not a JSON object.")
        return resp.parsed_json

    def _validate_synthesis(
        self,
        *,
        synth: dict[str, Any],
        allowed_ids: set[str],
        analyzed_ab: list[AnalyzedABComparison],
        proposed_comp: ComparisonItem | None,
        fallback_creative: list[CreativeRecommendationItem],
        fallback_comps: list[ComparisonItem],
        fallback_evidence: list[EvidenceRefItem],
        fallback_rationale: str,
    ) -> tuple[
        list[CreativeRecommendationItem],
        list[ComparisonItem],
        list[EvidenceRefItem],
        str,
    ]:
        # Validate creative recommendations and keep only grounded source_ids.
        creative_recs: list[CreativeRecommendationItem] = []
        raw_creative = synth.get("creative_recommendations")
        if isinstance(raw_creative, list):
            for item in raw_creative:
                if not isinstance(item, dict):
                    continue
                src_id = item.get("source_id")
                if src_id is not None and src_id not in allowed_ids:
                    item = {k: v for k, v in item.items() if k != "source_id"}
                creative_recs.append(CreativeRecommendationItem.model_validate(item))
        else:
            creative_recs = fallback_creative

        # Validate comparisons while preserving deterministic A/B data.
        comparisons: list[ComparisonItem] = []
        raw_comps = synth.get("comparisons")
        analyzed_by_id = {
            a.comparison_id: a.comparison_item for a in analyzed_ab
        }

        if isinstance(raw_comps, list):
            for item in raw_comps:
                if not isinstance(item, dict):
                    continue

                st = item.get("status")
                cid = item.get("comparison_id")

                if st == "analyzed" and cid in analyzed_by_id:
                    # Keep trusted deterministic arms, varied and held_fixed.
                    trusted = analyzed_by_id[cid].model_dump(mode="python")
                    trusted["finding"] = (
                        str(item.get("finding") or trusted.get("finding") or "")
                    )
                    comparisons.append(
                        ComparisonItem.model_validate(trusted)
                    )

                elif st == "proposed" and proposed_comp is not None:
                    # Keep proposed test structure and feasibility deterministic.
                    locked = proposed_comp.model_dump(mode="python")
                    locked["finding"] = (
                        str(item.get("finding") or locked.get("finding") or "")
                    )
                    locked["decision_rule"] = (
                        str(item.get("decision_rule") or locked.get("decision_rule") or "")
                    )
                    comparisons.append(
                        ComparisonItem.model_validate(locked)
                    )

            # Include every database-backed A/B comparison.
            present_ids = {
                c.comparison_id
                for c in comparisons
                if c.status == "analyzed"
            }

            for cid, fallback_item in analyzed_by_id.items():
                if cid not in present_ids:
                    comparisons.insert(0, fallback_item)

            if proposed_comp is not None and not any(
                c.status == "proposed" for c in comparisons
            ):
                comparisons.append(proposed_comp)

        else:
            comparisons = fallback_comps

        # Validate evidence_refs strictly against allowed_ids.
        evidence_refs: list[EvidenceRefItem] = []
        raw_ev = synth.get("evidence_refs")
        if isinstance(raw_ev, list):
            seen_ev: set[str] = set()
            for item in raw_ev:
                if not isinstance(item, dict):
                    continue
                sid = str(item.get("source_id", ""))
                if sid in allowed_ids and sid not in seen_ev:
                    seen_ev.add(sid)
                    evidence_refs.append(EvidenceRefItem.model_validate(item))
        if not evidence_refs:
            evidence_refs = fallback_evidence

        rationale = str(synth.get("rationale") or "").strip() or fallback_rationale
        return creative_recs, comparisons, evidence_refs, rationale
