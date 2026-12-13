"""Unit tests for metrics_engine, allocator, ab_analyzer, and 37-sample parity."""

from __future__ import annotations

import unittest
from datetime import date

from code.data.cutoff_queries import CutoffRepository
from code.data.store import DatasetStore
from code.models.schemas import (
    AdLimit,
    CampaignBrief,
    CaseEvidenceBundle,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
)
from code.tools.ab_analyzer import (
    analyze_ab_tests,
    build_proposed_comparison,
    detect_test_request,
    evaluate_test_feasibility,
    suggest_ab_test_proposal,
)
from code.tools.allocator import allocate_budget
from code.tools.metrics_engine import compute_case_metrics, evaluate_secondary_operator


def _make_synthetic_bundle(
    *,
    objective: str = "cost_per_outcome",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 10.0,
    budget_usd: float = 100.0,
    deliveries: list[DeliveryRecord] | None = None,
    outcomes: list[OutcomeReport] | None = None,
    secondaries: list[SecondaryReport] | None = None,
    limits: list[AdLimit] | None = None,
) -> CaseEvidenceBundle:
    req = MarketingRequest(
        case_id="case_syn",
        campaign_id="campaign_01",
        question="Allocate budget.",
        as_of=date(2026, 6, 5),
        decision_deadline=date(2026, 6, 7),
        budget_usd=budget_usd,
        objective=objective,  # type: ignore[arg-type]
        success_event="qualifying_order",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric="return_rate",
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=secondary_limit_pct,
    )
    brief = CampaignBrief(
        campaign_id="campaign_01",
        title="Synthetic",
        file_path="synthetic.md",
        raw_markdown="# Synthetic",
    )
    scope_ok = CaseScope(
        scope_id="scope_ok",
        case_id="case_syn",
        country="US",
        region="Boston",
        audience="adults",
        platform="Facebook",
        channel="feed",
        eligible=True,
        max_spend_usd=80.0,
    )
    scope_no = CaseScope(
        scope_id="scope_no",
        case_id="case_syn",
        country="US",
        region="Chicago",
        audience="adults",
        platform="Facebook",
        channel="feed",
        eligible=False,
        max_spend_usd=None,
    )
    return CaseEvidenceBundle(
        request=req,
        brief=brief,
        client_scopes=[scope_ok, scope_no],
        ads=[],
        deliveries=deliveries or [],
        active_ad_limits=limits or [],
        outcome_reports=outcomes or [],
        secondary_reports=secondaries or [],
    )


class DecisionEngineUnitTests(unittest.TestCase):
    """Focused tests on edge cases, zero-division, constraints, and sample parity."""

    def setUp(self) -> None:
        self.store = DatasetStore()
        self.repo = CutoffRepository(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_zero_division_and_unavailable_guards(self) -> None:
        d1 = DeliveryRecord(
            delivery_id="d_zero",
            scope_id="scope_ok",
            delivery_date=date(2026, 6, 1),
            impressions=1000,
            clicks=50,
            spend_usd=40.0,
            ad_id="ad_1",
        )
        out_zero = OutcomeReport(
            report_id="or_1",
            delivery_id="d_zero",
            event="qualifying_order",
            stage="outcome",
            count=0,
            reported_on=date(2026, 6, 3),
        )
        sec_zero_den = SecondaryReport(
            report_id="sr_1",
            delivery_id="d_zero",
            metric="return_rate",
            numerator=0,
            denominator=0,
            window_days=7,
            reported_on=date(2026, 6, 3),
        )
        bundle = _make_synthetic_bundle(
            deliveries=[d1],
            outcomes=[out_zero],
            secondaries=[sec_zero_den],
        )
        metrics = compute_case_metrics(bundle)
        self.assertEqual(len(metrics), 1)
        dm = metrics[0].decision_metric
        self.assertIsNone(dm.primary.value)
        self.assertEqual(dm.primary.status, "unavailable")
        self.assertIsNone(dm.secondary.value)
        self.assertEqual(dm.secondary.status, "unavailable")
        self.assertIsNone(dm.secondary.meets_limit)

        alloc = allocate_budget(bundle, metrics)
        self.assertEqual(alloc.allocations, [])
        self.assertEqual(alloc.unallocated_budget_usd, 100)

    def test_net_value_with_incentive_and_negative_exclusion(self) -> None:
        d_pos = DeliveryRecord(
            delivery_id="d_pos",
            scope_id="scope_ok",
            delivery_date=date(2026, 6, 1),
            impressions=1000,
            clicks=50,
            spend_usd=50.0,
            ad_id="ad_pos",
        )
        d_neg = DeliveryRecord(
            delivery_id="d_neg",
            scope_id="scope_ok",
            delivery_date=date(2026, 6, 1),
            impressions=1000,
            clicks=50,
            spend_usd=80.0,
            ad_id="ad_neg",
        )
        outcomes = [
            OutcomeReport(
                report_id="o1",
                delivery_id="d_pos",
                event="qualifying_order",
                stage="outcome",
                count=5,
                reported_on=date(2026, 6, 3),
            ),
            OutcomeReport(
                report_id="o2",
                delivery_id="d_neg",
                event="qualifying_order",
                stage="outcome",
                count=2,
                reported_on=date(2026, 6, 3),
            ),
        ]
        secondaries = [
            SecondaryReport(
                report_id="s1",
                delivery_id="d_pos",
                metric="return_rate",
                numerator=1,
                denominator=20,
                window_days=7,
                reported_on=date(2026, 6, 3),
            ),
            SecondaryReport(
                report_id="s2",
                delivery_id="d_neg",
                metric="return_rate",
                numerator=1,
                denominator=20,
                window_days=7,
                reported_on=date(2026, 6, 3),
            ),
        ]
        bundle = _make_synthetic_bundle(
            objective="net_value",
            outcome_value_usd=20.0,
            incentive_cost_usd=2.0,
            deliveries=[d_pos, d_neg],
            outcomes=outcomes,
            secondaries=secondaries,
        )
        metrics = compute_case_metrics(bundle)
        by_ad = {m.ad_variant_id: m for m in metrics}
        # 5 * (20 - 2) - 50 = 40.0
        self.assertEqual(by_ad["ad_pos"].decision_metric.primary.value, 40.0)
        # 2 * (20 - 2) - 80 = -44.0 (excluded from allocation)
        self.assertEqual(by_ad["ad_neg"].decision_metric.primary.value, -44.0)

        alloc = allocate_budget(bundle, metrics)
        self.assertEqual(len(alloc.allocations), 1)
        self.assertEqual(alloc.allocations[0].ad_variant_id, "ad_pos")
        self.assertEqual(alloc.allocations[0].allocation_usd, 80)
        self.assertEqual(alloc.unallocated_budget_usd, 20)

    def test_secondary_operators_and_multi_delivery_pooling(self) -> None:
        self.assertTrue(evaluate_secondary_operator(1, 10, "<=", 10.0))
        self.assertFalse(evaluate_secondary_operator(2, 19, "<=", 10.0))
        self.assertTrue(evaluate_secondary_operator(94, 100, ">=", 94.0))
        self.assertFalse(evaluate_secondary_operator(93, 100, ">=", 94.0))

        # Two deliveries for the same (ad_id, scope_id) must pool spend, outcomes, and secondary counts.
        d1 = DeliveryRecord(
            delivery_id="d1",
            scope_id="scope_ok",
            delivery_date=date(2026, 6, 1),
            impressions=500,
            clicks=20,
            spend_usd=30.0,
            ad_id="ad_pool",
        )
        d2 = DeliveryRecord(
            delivery_id="d2",
            scope_id="scope_ok",
            delivery_date=date(2026, 6, 2),
            impressions=500,
            clicks=30,
            spend_usd=30.0,
            ad_id="ad_pool",
        )
        outcomes = [
            OutcomeReport(
                report_id="o1",
                delivery_id="d1",
                event="qualifying_order",
                stage="outcome",
                count=5,
                reported_on=date(2026, 6, 3),
            ),
            OutcomeReport(
                report_id="o2",
                delivery_id="d2",
                event="qualifying_order",
                stage="outcome",
                count=10,
                reported_on=date(2026, 6, 4),
            ),
        ]
        secondaries = [
            SecondaryReport(
                report_id="s1",
                delivery_id="d1",
                metric="return_rate",
                numerator=1,
                denominator=10,
                window_days=7,
                reported_on=date(2026, 6, 3),
            ),
            SecondaryReport(
                report_id="s2",
                delivery_id="d2",
                metric="return_rate",
                numerator=1,
                denominator=15,
                window_days=7,
                reported_on=date(2026, 6, 4),
            ),
        ]
        bundle = _make_synthetic_bundle(
            deliveries=[d1, d2],
            outcomes=outcomes,
            secondaries=secondaries,
        )
        metrics = compute_case_metrics(bundle)
        self.assertEqual(len(metrics), 1)
        dm = metrics[0].decision_metric
        # Pooled: 60 / 15 = 4.0; secondary: 2 / 25 = 8.0%
        self.assertEqual(dm.primary.value, 4.0)
        self.assertEqual(dm.secondary.value, 8.0)
        self.assertTrue(dm.secondary.meets_limit)

    def test_ab_analyzer_and_test_feasibility(self) -> None:
        sreqs = {r.case_id: r for r in self.store.load_sample_requests()}

        # case_01: ab-test_01 (video vs text) + proposed Seattle test
        b01 = self.repo.build_case_bundle(sreqs["case_01"])
        analyzed_01 = analyze_ab_tests(b01)
        self.assertEqual(len(analyzed_01), 1)
        self.assertEqual(analyzed_01[0].comparison_id, "ab-test_01")
        self.assertFalse(analyzed_01[0].is_confounded)
        self.assertEqual(analyzed_01[0].arms[0].primary_value, 6.0)
        self.assertEqual(analyzed_01[0].arms[1].primary_value, 9.0)

        m01 = compute_case_metrics(b01)
        a01 = allocate_budget(b01, m01)
        prop_01 = suggest_ab_test_proposal(b01, m01, a01.unallocated_budget_usd)
        self.assertIsNotNone(prop_01)
        self.assertEqual(prop_01.status, "proposed")
        self.assertIsNone(prop_01.comparison_id)

        # case_32: ab-test_32 changed both flavor and composition (confounded)
        b32 = self.repo.build_case_bundle(sreqs["case_32"])
        analyzed_32 = analyze_ab_tests(b32)
        self.assertEqual(len(analyzed_32), 1)
        self.assertEqual(analyzed_32[0].comparison_id, "ab-test_32")

        # Feasibility helper
        fits_b, fits_d = evaluate_test_feasibility(
            test_cost_usd=50.0,
            available_for_test_usd=30.0,
            expected_settle_date=date(2026, 11, 30),
            test_deadline=date(2026, 11, 28),
        )
        self.assertFalse(fits_b)
        self.assertFalse(fits_d)

        comp = build_proposed_comparison(
            arms=["A", "B"],
            varied=["headline"],
            held_fixed=["audience", "placement"],
            decision_rule="Switch if B lowers CPO.",
            estimated_cost_usd=50,
            available_for_test_usd=60,
            fits_deadline=True,
        )
        self.assertTrue(comp.fits_budget)
        self.assertTrue(comp.fits_deadline)

        # Verify detect_test_request identifies all 7 sample cases that have proposed comparisons.
        souts = {o.case_id: o for o in self.store.load_sample_outputs()}
        for cid, req in sreqs.items():
            has_proposed = any(c.status == "proposed" for c in souts[cid].comparisons)
            if has_proposed:
                self.assertTrue(detect_test_request(req.question), f"Missed test request in {cid}")

    def test_all_37_sample_cases_match_worked_outputs(self) -> None:
        sreqs = self.store.load_sample_requests()
        souts = {o.case_id: o for o in self.store.load_sample_outputs()}

        for req in sreqs:
            bundle = self.repo.build_case_bundle(req)
            exp = souts[req.case_id]

            placements = compute_case_metrics(bundle)
            alloc_res = allocate_budget(bundle, placements)
            ab_res = analyze_ab_tests(bundle)

            # 1. Exact allocations & unallocated budget parity
            gen_alloc = {
                (a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd)
                for a in alloc_res.allocations
            }
            exp_alloc = {
                (a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd)
                for a in exp.allocations
            }
            self.assertEqual(gen_alloc, exp_alloc, f"{req.case_id} allocations mismatch")
            self.assertAlmostEqual(
                float(alloc_res.unallocated_budget_usd),
                float(exp.unallocated_budget_usd),
                places=6,
                msg=f"{req.case_id} unallocated mismatch",
            )
            self.assertLessEqual(
                sum(float(a.allocation_usd) for a in alloc_res.allocations),
                req.budget_usd + 1e-9,
            )

            # 2. Exact decision_metrics parity on all evaluated (ad_id, scope_id) pairs
            gen_dm = {(p.ad_variant_id, p.scope.scope_id): p.decision_metric for p in placements}
            exp_dm = {(d.ad_variant_id, d.scope.scope_id): d for d in exp.decision_metrics}
            self.assertEqual(set(gen_dm.keys()), set(exp_dm.keys()), f"{req.case_id} metric keys")
            for k, g in gen_dm.items():
                e = exp_dm[k]
                self.assertEqual(g.primary.value, e.primary.value, f"{req.case_id} {k} primary.value")
                self.assertEqual(g.primary.status, e.primary.status, f"{req.case_id} {k} primary.status")
                self.assertEqual(g.secondary.value, e.secondary.value, f"{req.case_id} {k} secondary.value")
                self.assertEqual(g.secondary.status, e.secondary.status, f"{req.case_id} {k} secondary.status")
                self.assertEqual(g.secondary.meets_limit, e.secondary.meets_limit, f"{req.case_id} {k} meets_limit")

            # 3. Exact analyzed A/B test ID parity
            exp_ab_ids = {c.comparison_id for c in exp.comparisons if c.status == "analyzed"}
            gen_ab_ids = {a.comparison_id for a in ab_res}
            self.assertEqual(gen_ab_ids, exp_ab_ids, f"{req.case_id} analyzed ab_tests mismatch")


if __name__ == "__main__":
    unittest.main()
