"""Unit tests for CreativeInspector, GeminiClient, AgentOrchestrator, and scored edge cases."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path

import httpx

from code.agent.gemini_client import GeminiAPIError, GeminiClient, UsageTracker
from code.agent.orchestrator import AgentOrchestrator, extract_question_requirements
from code.config import GeminiRuntimeConfig, redact_secrets
from code.data.cutoff_queries import CutoffRepository
from code.data.store import DatasetStore
from code.models.schemas import AdVariant
from code.tools.creative_inspector import CreativeInspector


class AgentPipelineTests(unittest.TestCase):
    """Test multimodal creative inspection, Gemini client resilience, and orchestration."""

    def setUp(self) -> None:
        self.store = DatasetStore()
        self.repo = CutoffRepository(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_creative_inspector_missing_and_api_unavailable_never_invents_visuals(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            inspector = CreativeInspector(
                gemini_client=None,
                cache_path=Path(tmpdir) / "cache.json",
            )
            text_ad = AdVariant(
                ad_id="ad_txt",
                campaign_id="campaign_03",
                ad_copy="Order in app.",
                cta="Install Now",
                media_path="",
                ad_source="campaign",
                brand="Starbucks",
            )
            obs_txt = inspector.inspect_ad_asset(text_ad, case_id="case_01")
            self.assertEqual(obs_txt.status, "text_only")
            self.assertEqual(obs_txt.objects_and_scenes, [])

            missing_ad = AdVariant(
                ad_id="ad_miss",
                campaign_id="campaign_03",
                ad_copy="Order in app.",
                cta="Install Now",
                media_path="media/starbucks/does-not-exist.mp4",
                ad_source="campaign",
                brand="Starbucks",
            )
            obs_miss = inspector.inspect_ad_asset(missing_ad, case_id="case_01")
            self.assertEqual(obs_miss.status, "missing_asset")
            self.assertEqual(obs_miss.summary, "")

            real_ad = AdVariant(
                ad_id="ad_13",
                campaign_id="campaign_03",
                ad_copy="On a tight break?",
                cta="Install Now",
                media_path="media/starbucks/scheduled-pickup-1094349916323568.mp4",
                ad_source="campaign",
                brand="Starbucks",
            )
            obs_unavail = inspector.inspect_ad_asset(real_ad, case_id="case_01")
            self.assertEqual(obs_unavail.status, "api_unavailable")
            self.assertEqual(obs_unavail.summary, "")

    def test_gemini_client_retry_usage_and_secret_redaction(self) -> None:
        calls = {"count": 0}
        fake_secret = "AIzaSyTestFakeSecretKey12345"

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            if calls["count"] == 1:
                return httpx.Response(429, json={"error": {"message": "Rate limited"}})
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "summary": "Phone screen showing order ahead.",
                                                "opening_scene": "Coffee cup on counter",
                                                "objects_and_scenes": ["coffee cup", "phone"],
                                                "on_screen_text": ["Order ahead in the app"],
                                                "product_placement": "Phone UI at center",
                                                "cta_elements": "Order ahead button",
                                                "key_timestamps": [
                                                    {"range": "00:03–00:04", "description": "Phone order shot"}
                                                ],
                                                "potential_issues_or_hooks": ["Show phone earlier"],
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 120,
                        "candidatesTokenCount": 45,
                        "totalTokenCount": 165,
                    },
                },
            )

        old_key = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = fake_secret
        try:
            self.assertIn("[REDACTED_API_KEY]", redact_secrets(f"Error using key={fake_secret}"))

            transport = httpx.MockTransport(handler)
            http_client = httpx.Client(transport=transport)
            tracker = UsageTracker()
            client = GeminiClient(
                config=GeminiRuntimeConfig(max_retries=2),
                tracker=tracker,
                http_client=http_client,
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                inspector = CreativeInspector(
                    gemini_client=client,
                    cache_path=Path(tmpdir) / "creative_cache.json",
                )
                ad = AdVariant(
                    ad_id="ad_13",
                    campaign_id="campaign_03",
                    ad_copy="On a tight break?",
                    cta="Install Now",
                    media_path="media/starbucks/scheduled-pickup-1094349916323568.mp4",
                    ad_source="campaign",
                    brand="Starbucks",
                )
                obs1 = inspector.inspect_ad_asset(ad, case_id="case_01", segment_windows=["00:03–00:04"])
                self.assertEqual(obs1.status, "inspected")
                self.assertEqual(calls["count"], 2)
                self.assertEqual(obs1.on_screen_text, ["Order ahead in the app"])

                # Second call must hit disk cache without making another HTTP call.
                obs2 = inspector.inspect_ad_asset(ad, case_id="case_01", segment_windows=["00:03–00:04"])
                self.assertEqual(obs2.status, "cached")
                self.assertEqual(calls["count"], 2)
                self.assertEqual(len(tracker.records), 1)
                self.assertEqual(tracker.records[0].total_tokens, 165)

            http_client.close()
        finally:
            if old_key is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = old_key

    def test_orchestrator_with_mocked_gemini_and_hallucination_guard(self) -> None:
        fake_secret = "AIzaSyAnotherFakeKey999"

        def handler(request: httpx.Request) -> httpx.Response:
            payload = {
                "creative_recommendations": [
                    {
                        "ad_variant_id": "ad_13",
                        "element": "video opening",
                        "reference": "00:03–00:04",
                        "proposed_change": "Open with the order-ahead phone shot.",
                        "reason": "Highest CTA click rate at 00:03–00:04.",
                        "source_id": "video-segment_02",
                    },
                    {
                        "ad_variant_id": "ad_13",
                        "element": "post-cutoff guard",
                        "proposed_change": "Ignore post-cutoff ref.",
                        "source_id": "secondary-report_05",  # post-cutoff -> must be stripped!
                    },
                ],
                "comparisons": [
                    {
                        "status": "analyzed",
                        "comparison_id": "ab-test_01",
                        "arms": ["arm_01", "arm_02"],
                        "varied": ["video attached vs text only"],
                        "held_fixed": ["copy", "CTA", "audience", "placement", "spend"],
                        "finding": "Video cost $6/order (12% uninstalls, failed); text cost $9/order (4%, passed).",
                    },
                    {
                        "status": "proposed",
                        "comparison_id": "should_be_forced_null",
                        "arms": ["current opening", "order-ahead opener"],
                        "varied": ["opening scene"],
                        "held_fixed": ["Seattle audience", "copy", "CTA", "placement"],
                        "decision_rule": "Switch if CPO drops and 7-day uninstalls stay <= 10%.",
                    },
                ],
                "evidence_refs": [
                    {"source_id": "case_01", "detail": "$180 budget, <= 10% uninstall limit."},
                    {"source_id": "secondary-report_05", "detail": "Post-cutoff report must be dropped!"},
                    {"source_id": "invented-id_999", "detail": "Hallucinated ID must be dropped!"},
                ],
                "rationale": "Fund Boston text ($55) and Seattle video ($110), leaving $15 unallocated.",
            }
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}],
                    "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 150, "totalTokenCount": 650},
                },
            )

        old_key = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = fake_secret
        try:
            http_client = httpx.Client(transport=httpx.MockTransport(handler))
            client = GeminiClient(config=GeminiRuntimeConfig(max_retries=1), http_client=http_client)
            sreqs = {r.case_id: r for r in self.store.load_sample_requests()}

            with tempfile.TemporaryDirectory() as tmpdir:
                inspector = CreativeInspector(
                    gemini_client=client,
                    cache_path=Path(tmpdir) / "cache.json",
                )
                orch = AgentOrchestrator(
                    store=self.store,
                    gemini_client=client,
                    inspector=inspector,
                    traces_dir=Path(tmpdir) / "traces",
                )
                res = orch.run_case(sreqs["case_01"], use_gemini=True, save_trace=True)

                self.assertTrue(res.used_gemini_synthesis)
                self.assertTrue(res.plan.reconciles_with(180.0))
                # Deterministic allocations preserved
                alloc_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in res.plan.allocations}
                self.assertEqual(alloc_map, {("ad_12", "scope_110"): 55, ("ad_13", "scope_29"): 110})
                self.assertEqual(res.plan.unallocated_budget_usd, 15)
                # Proposed comparison_id forced to None
                prop = next(c for c in res.plan.comparisons if c.status == "proposed")
                self.assertIsNone(prop.comparison_id)
                # Post-cutoff and hallucinated source IDs stripped
                ev_ids = {e.source_id for e in res.plan.evidence_refs}
                self.assertEqual(ev_ids, {"case_01"})
                self.assertIsNone(res.plan.creative_recommendations[1].source_id)
                # Trace saved without leaking API key
                trace_text = (Path(tmpdir) / "traces" / "case_01.json").read_text(encoding="utf-8")
                self.assertNotIn(fake_secret, trace_text)

            http_client.close()
        finally:
            if old_key is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = old_key

    def test_orchestrator_deterministic_fallback_preserves_37_sample_parity(self) -> None:
        sreqs = self.store.load_sample_requests()
        souts = {o.case_id: o for o in self.store.load_sample_outputs()}

        with tempfile.TemporaryDirectory() as tmpdir:
            orch = AgentOrchestrator(
                store=self.store,
                gemini_client=None,
                inspector=CreativeInspector(gemini_client=None, cache_path=Path(tmpdir) / "cache.json"),
                traces_dir=Path(tmpdir) / "traces",
            )
            for req in sreqs:
                res = orch.run_case(req, use_gemini=False, save_trace=False)
                exp = souts[req.case_id]
                self.assertFalse(res.used_gemini_synthesis)
                self.assertTrue(res.plan.reconciles_with(req.budget_usd))
                self.assertEqual(
                    {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in res.plan.allocations},
                    {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in exp.allocations},
                )
                self.assertAlmostEqual(
                    float(res.plan.unallocated_budget_usd),
                    float(exp.unallocated_budget_usd),
                    places=6,
                )

    def test_scored_special_requirements_and_allocations(self) -> None:
        scored = {r.case_id: r for r in self.store.load_requests()}
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = AgentOrchestrator(
                store=self.store,
                gemini_client=None,
                inspector=CreativeInspector(gemini_client=None, cache_path=Path(tmpdir) / "cache.json"),
                traces_dir=Path(tmpdir) / "traces",
            )

            # case_36: prompt-embedded per-ad contribution ($22 for ad_09, $25 for ad_11)
            res36 = orch.run_case(scored["case_36"], use_gemini=False, save_trace=False)
            self.assertEqual(res36.requirements.unit_value_overrides, {"ad_09": 22.0, "ad_11": 25.0})
            self.assertTrue(res36.plan.reconciles_with(scored["case_36"].budget_usd))
            self.assertTrue(any(dm.primary.status == "confirmed" for dm in res36.plan.decision_metrics))

            # case_50: test cost ($22*2 + $6 = $50) and deadline (Jan 28 + 1 + 2 = Jan 31 <= Jan 31)
            res50 = orch.run_case(scored["case_50"], use_gemini=False, save_trace=False)
            self.assertEqual(res50.requirements.test_cost_usd, 50)
            self.assertEqual(res50.requirements.expected_test_settle_date, date(2026, 1, 31))
            self.assertEqual(res50.requirements.test_deadline, date(2026, 1, 31))
            prop50 = next(c for c in res50.plan.comparisons if c.status == "proposed")
            self.assertEqual(prop50.estimated_cost_usd, 50)
            self.assertTrue(prop50.fits_deadline)

            # case_59: mutually exclusive full-budget alternatives + incentive cost + projected status
            res59 = orch.run_case(scored["case_59"], use_gemini=False, save_trace=False)
            self.assertTrue(res59.requirements.mutually_exclusive_full_budget)
            self.assertEqual(res59.requirements.unit_value_overrides, {"ad_101": 9.2, "ad_102": 6.3})
            self.assertLessEqual(len(res59.plan.allocations), 1)
            self.assertTrue(res59.plan.reconciles_with(scored["case_59"].budget_usd))
            self.assertTrue(any(dm.primary.status == "projected" for dm in res59.plan.decision_metrics))

            # case_121: setup fee ($27*2 + $6 = $60)
            b121 = self.repo.build_case_bundle(scored["case_121"])
            req121 = extract_question_requirements(b121)
            self.assertEqual(req121.test_cost_usd, 60)


if __name__ == "__main__":
    unittest.main()
