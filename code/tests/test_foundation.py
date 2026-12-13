"""Foundation tests for schemas, data loading, and cutoff-aware SQLite queries."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from code.config import OUTPUT_CSV_COLUMNS, SQLITE_DB_FILES
from code.data.cutoff_queries import CutoffRepository
from code.data.store import DatasetStore, write_output_csv
from code.models.schemas import CampaignPlanRow


class FoundationTests(unittest.TestCase):
    """Verify data loading, output schema parity, and as_of cutoff enforcement."""

    def setUp(self) -> None:
        self.store = DatasetStore()
        self.repo = CutoffRepository(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_load_requests_and_briefs(self) -> None:
        scored = self.store.load_requests()
        samples = self.store.load_sample_requests()
        briefs = self.store.load_briefs()

        self.assertEqual(len(scored), 500)
        self.assertEqual(len(samples), 37)
        self.assertEqual(len(briefs), 30)

        for req in scored + samples:
            self.assertIn(req.campaign_id, briefs)

    def test_all_eight_sqlite_dbs_open_read_only(self) -> None:
        self.assertEqual(len(SQLITE_DB_FILES), 8)
        for db_name in SQLITE_DB_FILES:
            conn = self.store.get_connection(db_name)
            row = conn.execute("SELECT 1").fetchone()
            self.assertEqual(row[0], 1)

    def test_sample_output_schema_and_budget_reconciliation(self) -> None:
        sample_reqs = {r.case_id: r for r in self.store.load_sample_requests()}
        sample_outputs = self.store.load_sample_outputs()
        self.assertEqual(len(sample_outputs), 37)

        for plan in sample_outputs:
            req = sample_reqs[plan.case_id]
            self.assertTrue(
                plan.reconciles_with(req.budget_usd),
                f"{plan.case_id} failed budget reconciliation",
            )
            csv_dict = plan.to_csv_dict()
            self.assertEqual(tuple(csv_dict.keys()), OUTPUT_CSV_COLUMNS)
            reparsed = CampaignPlanRow.from_csv_dict(
                {k: str(v) for k, v in csv_dict.items()}
            )
            self.assertEqual(reparsed.case_id, plan.case_id)

    def test_case_01_cutoff_excludes_post_as_of_report(self) -> None:
        samples = {r.case_id: r for r in self.store.load_sample_requests()}
        bundle = self.repo.build_case_bundle(samples["case_01"])

        self.assertEqual(bundle.brief.campaign_id, "campaign_03")
        self.assertEqual({s.scope_id for s in bundle.client_scopes}, {"scope_110", "scope_29"})
        self.assertEqual(len(bundle.deliveries), 4)

        sec_ids = {s.report_id for s in bundle.secondary_reports}
        self.assertIn("secondary-report_04", sec_ids)
        self.assertNotIn("secondary-report_05", sec_ids)
        self.assertIn(
            "secondary-report_05",
            bundle.excluded_post_cutoff_ids.get("secondary_reports", []),
        )

        # Verify Boston ad-limit_01 and video-segment_02
        self.assertEqual(len(bundle.active_ad_limits), 1)
        self.assertEqual(bundle.active_ad_limits[0].limit_id, "ad-limit_01")
        self.assertEqual(bundle.active_ad_limits[0].max_spend_usd, 55.0)
        self.assertEqual(bundle.active_ad_limits[0].remaining_capacity, 12)

        seg_map = {v.segment_report_id: v for v in bundle.video_segment_metrics}
        self.assertIn("video-segment_02", seg_map)
        self.assertEqual(seg_map["video-segment_02"].timestamp_range, "00:03–00:04")

    def test_future_effective_ad_limit_not_activated_early(self) -> None:
        scored = {r.case_id: r for r in self.store.load_requests()}
        bundle = self.repo.build_case_bundle(scored["case_557"])

        active = {
            (lim.scope_id, lim.ad_id): lim for lim in bundle.active_ad_limits
        }
        future = {
            (lim.scope_id, lim.ad_id): lim for lim in bundle.future_ad_limits
        }
        self.assertIn(("scope_1017", "ad_50"), active)
        self.assertEqual(active[("scope_1017", "ad_50")].limit_id, "ad-limit_429")
        self.assertEqual(active[("scope_1017", "ad_50")].max_spend_usd, 0.0)
        self.assertIn(("scope_1017", "ad_50"), future)
        self.assertEqual(future[("scope_1017", "ad_50")].limit_id, "ad-limit_430")

    def test_all_sample_bundles_respect_as_of_cutoff(self) -> None:
        self._assert_bundles_respect_cutoff(self.store.load_sample_requests())

    def test_all_scored_bundles_respect_as_of_cutoff(self) -> None:
        self._assert_bundles_respect_cutoff(self.store.load_requests())

    def _assert_bundles_respect_cutoff(self, requests: list) -> None:
        for req in requests:
            bundle = self.repo.build_case_bundle(req)
            self.assertGreaterEqual(len(bundle.client_scopes), 1, req.case_id)
            for d in bundle.deliveries + bundle.peer_deliveries:
                self.assertLessEqual(d.delivery_date, req.as_of)
            for lim in bundle.active_ad_limits:
                self.assertLessEqual(lim.reported_on, req.as_of)
                self.assertLessEqual(lim.effective_on, req.as_of)
            for out in bundle.outcome_reports:
                self.assertLessEqual(out.reported_on, req.as_of)
            for sec in bundle.secondary_reports:
                self.assertLessEqual(sec.reported_on, req.as_of)
            for ab in bundle.ab_test_rows:
                self.assertLessEqual(ab.reported_on, req.as_of)
            for vid in bundle.video_segment_metrics:
                self.assertLessEqual(vid.reported_on, req.as_of)

    def test_write_output_csv_lf_and_header(self) -> None:
        sample_outputs = self.store.load_sample_outputs()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "out.csv"
            written = write_output_csv(sample_outputs, out_path)
            self.assertEqual(written, 37)

            raw_bytes = out_path.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)

            with out_path.open(encoding="utf-8", newline="") as handle:
                reader = list(csv.DictReader(handle))
                self.assertEqual(len(reader), 37)
                self.assertEqual(tuple(reader[0].keys()), OUTPUT_CSV_COLUMNS)


if __name__ == "__main__":
    unittest.main()
