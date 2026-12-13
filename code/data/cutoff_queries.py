"""Cutoff-aware SQLite queries enforcing as_of temporal boundaries."""

from __future__ import annotations

from datetime import date
from typing import Iterable

from code.data.store import DatasetStore
from code.models.schemas import (
    ABTestArmRow,
    AdLimit,
    AdVariant,
    CaseEvidenceBundle,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)


def _in_clause(items: Iterable[str]) -> tuple[str, list[str]]:
    values = list(items)
    if not values:
        raise ValueError("_in_clause requires at least one item")
    return ",".join("?" * len(values)), values


class CutoffRepository:
    """Retrieves case evidence strictly bounded by each request's as_of date."""

    def __init__(self, store: DatasetStore) -> None:
        self.store = store

    def get_client_scopes(self, case_id: str) -> list[CaseScope]:
        """Return all client scopes registered for case_id."""
        conn = self.store.get_connection("case_scopes")
        rows = conn.execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
        return [CaseScope.model_validate(dict(r)) for r in rows]

    def get_ads_for_campaign(self, campaign_id: str) -> list[AdVariant]:
        """Return both campaign and peer ad variants linked to campaign_id."""
        conn = self.store.get_connection("ads")
        rows = conn.execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        ).fetchall()
        return [AdVariant.model_validate(dict(r)) for r in rows]

    def get_deliveries(
        self, scope_ids: list[str], as_of: date
    ) -> tuple[list[DeliveryRecord], list[str]]:
        """Return deliveries for scope_ids with delivery_date <= as_of, plus excluded IDs."""
        if not scope_ids:
            return [], []
        ph, params = _in_clause(scope_ids)
        conn = self.store.get_connection("delivery_report")
        rows = conn.execute(
            f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) ORDER BY delivery_id",
            params,
        ).fetchall()
        as_of_iso = as_of.isoformat()
        included: list[DeliveryRecord] = []
        excluded: list[str] = []
        for row in rows:
            data = dict(row)
            if data["delivery_date"] <= as_of_iso:
                included.append(DeliveryRecord.model_validate(data))
            else:
                excluded.append(data["delivery_id"])
        return included, excluded

    def get_peer_deliveries_and_scopes(
        self, peer_ad_ids: list[str], as_of: date
    ) -> tuple[list[DeliveryRecord], list[CaseScope]]:
        """Return cutoff-valid deliveries and peer scopes (case_id IS NULL) for peer ads."""
        if not peer_ad_ids:
            return [], []
        ph, params = _in_clause(peer_ad_ids)
        as_of_iso = as_of.isoformat()
        conn_d = self.store.get_connection("delivery_report")
        d_rows = conn_d.execute(
            f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
            [*params, as_of_iso],
        ).fetchall()
        deliveries = [DeliveryRecord.model_validate(dict(r)) for r in d_rows]
        scope_ids = sorted({d.scope_id for d in deliveries})
        if not scope_ids:
            return deliveries, []
        s_ph, s_params = _in_clause(scope_ids)
        conn_s = self.store.get_connection("case_scopes")
        s_rows = conn_s.execute(
            f"SELECT * FROM case_scopes WHERE scope_id IN ({s_ph}) AND case_id IS NULL ORDER BY scope_id",
            s_params,
        ).fetchall()
        scopes = [CaseScope.model_validate(dict(r)) for r in s_rows]
        return deliveries, scopes

    def get_ad_limits(
        self, scope_ids: list[str], as_of: date
    ) -> tuple[list[AdLimit], list[AdLimit], list[str]]:
        """Return latest active ad limits (reported_on <= as_of and effective_on <= as_of),
        future-effective limits (reported_on <= as_of and effective_on > as_of),
        and excluded post-cutoff limit IDs (reported_on > as_of).
        """
        if not scope_ids:
            return [], [], []
        ph, params = _in_clause(scope_ids)
        conn = self.store.get_connection("ad_limits")
        rows = conn.execute(
            f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) ORDER BY reported_on, effective_on, limit_id",
            params,
        ).fetchall()
        as_of_iso = as_of.isoformat()
        latest_active: dict[tuple[str, str], AdLimit] = {}
        latest_future: dict[tuple[str, str], AdLimit] = {}
        excluded: list[str] = []

        for row in rows:
            data = dict(row)
            if data["reported_on"] > as_of_iso:
                excluded.append(data["limit_id"])
                continue
            limit = AdLimit.model_validate(data)
            key = (limit.scope_id, limit.ad_id)
            if data["effective_on"] <= as_of_iso:
                prev = latest_active.get(key)
                if prev is None or (limit.reported_on, limit.effective_on, limit.limit_id) > (
                    prev.reported_on,
                    prev.effective_on,
                    prev.limit_id,
                ):
                    latest_active[key] = limit
            else:
                prev = latest_future.get(key)
                if prev is None or (limit.reported_on, limit.effective_on, limit.limit_id) > (
                    prev.reported_on,
                    prev.effective_on,
                    prev.limit_id,
                ):
                    latest_future[key] = limit

        active_list = sorted(latest_active.values(), key=lambda x: x.limit_id)
        future_list = sorted(latest_future.values(), key=lambda x: x.limit_id)
        return active_list, future_list, excluded

    def get_outcome_reports(
        self, delivery_ids: list[str], as_of: date
    ) -> tuple[list[OutcomeReport], list[str]]:
        """Return latest outcome/funnel report per (delivery_id, event) with reported_on <= as_of."""
        if not delivery_ids:
            return [], []
        ph, params = _in_clause(delivery_ids)
        conn = self.store.get_connection("outcome_reports")
        rows = conn.execute(
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph}) ORDER BY reported_on, report_id",
            params,
        ).fetchall()
        as_of_iso = as_of.isoformat()
        latest: dict[tuple[str, str], OutcomeReport] = {}
        excluded: list[str] = []

        for row in rows:
            data = dict(row)
            if data["reported_on"] > as_of_iso:
                excluded.append(data["report_id"])
                continue
            report = OutcomeReport.model_validate(data)
            key = (report.delivery_id, report.event)
            prev = latest.get(key)
            if prev is None or (report.reported_on, report.report_id) > (
                prev.reported_on,
                prev.report_id,
            ):
                latest[key] = report

        return sorted(latest.values(), key=lambda x: x.report_id), excluded

    def get_secondary_reports(
        self, delivery_ids: list[str], as_of: date
    ) -> tuple[list[SecondaryReport], list[str]]:
        """Return latest secondary metric report per (delivery_id, metric) with reported_on <= as_of."""
        if not delivery_ids:
            return [], []
        ph, params = _in_clause(delivery_ids)
        conn = self.store.get_connection("secondary_reports")
        rows = conn.execute(
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph}) ORDER BY reported_on, report_id",
            params,
        ).fetchall()
        as_of_iso = as_of.isoformat()
        latest: dict[tuple[str, str], SecondaryReport] = {}
        excluded: list[str] = []

        for row in rows:
            data = dict(row)
            if data["reported_on"] > as_of_iso:
                excluded.append(data["report_id"])
                continue
            report = SecondaryReport.model_validate(data)
            key = (report.delivery_id, report.metric)
            prev = latest.get(key)
            if prev is None or (report.reported_on, report.report_id) > (
                prev.reported_on,
                prev.report_id,
            ):
                latest[key] = report

        return sorted(latest.values(), key=lambda x: x.report_id), excluded

    def get_ab_tests(
        self, delivery_ids: list[str], as_of: date
    ) -> tuple[list[ABTestArmRow], list[str]]:
        """Return A/B test arm rows referencing delivery_ids with reported_on <= as_of."""
        if not delivery_ids:
            return [], []
        ph, params = _in_clause(delivery_ids)
        conn = self.store.get_connection("ab_tests")
        comp_rows = conn.execute(
            f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph})",
            params,
        ).fetchall()
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return [], []
        c_ph, c_params = _in_clause(comp_ids)
        rows = conn.execute(
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({c_ph}) ORDER BY comparison_id, arm_id, delivery_id",
            c_params,
        ).fetchall()
        as_of_iso = as_of.isoformat()
        included: list[ABTestArmRow] = []
        excluded: list[str] = []
        for row in rows:
            data = dict(row)
            if data["reported_on"] <= as_of_iso:
                included.append(ABTestArmRow.model_validate(data))
            else:
                excluded.append(f"{data['comparison_id']}:{data['arm_id']}:{data['delivery_id']}")
        return included, excluded

    def get_video_segment_metrics(
        self, delivery_ids: list[str], as_of: date
    ) -> tuple[list[VideoSegmentMetric], list[str]]:
        """Return video segment metrics for delivery_ids with reported_on <= as_of."""
        if not delivery_ids:
            return [], []
        ph, params = _in_clause(delivery_ids)
        conn = self.store.get_connection("video_segment_metrics")
        rows = conn.execute(
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph}) ORDER BY delivery_id, segment_start_ms, segment_report_id",
            params,
        ).fetchall()
        as_of_iso = as_of.isoformat()
        included: list[VideoSegmentMetric] = []
        excluded: list[str] = []
        for row in rows:
            data = dict(row)
            if data["reported_on"] <= as_of_iso:
                included.append(VideoSegmentMetric.model_validate(data))
            else:
                excluded.append(data["segment_report_id"])
        return included, excluded

    def build_case_bundle(self, request: MarketingRequest) -> CaseEvidenceBundle:
        """Assemble the complete cutoff-filtered evidence bundle for one MarketingRequest."""
        brief = self.store.get_brief(request.campaign_id)
        client_scopes = self.get_client_scopes(request.case_id)
        client_scope_ids = [s.scope_id for s in client_scopes]
        ads = self.get_ads_for_campaign(request.campaign_id)

        deliveries, excluded_deliveries = self.get_deliveries(client_scope_ids, request.as_of)
        client_delivery_ids = [d.delivery_id for d in deliveries]

        peer_ad_ids = [a.ad_id for a in ads if a.ad_source == "peer"]
        peer_deliveries, peer_scopes = self.get_peer_deliveries_and_scopes(peer_ad_ids, request.as_of)
        all_delivery_ids = client_delivery_ids + [d.delivery_id for d in peer_deliveries]

        active_limits, future_limits, excluded_limits = self.get_ad_limits(
            client_scope_ids, request.as_of
        )
        outcomes, excluded_outcomes = self.get_outcome_reports(all_delivery_ids, request.as_of)
        secondaries, excluded_secondaries = self.get_secondary_reports(
            all_delivery_ids, request.as_of
        )
        ab_rows, excluded_ab = self.get_ab_tests(client_delivery_ids, request.as_of)
        video_segments, excluded_video = self.get_video_segment_metrics(
            all_delivery_ids, request.as_of
        )

        excluded_map = {
            k: v
            for k, v in {
                "delivery_report": excluded_deliveries,
                "ad_limits": excluded_limits,
                "outcome_reports": excluded_outcomes,
                "secondary_reports": excluded_secondaries,
                "ab_tests": excluded_ab,
                "video_segment_metrics": excluded_video,
            }.items()
            if v
        }

        return CaseEvidenceBundle(
            request=request,
            brief=brief,
            client_scopes=client_scopes,
            peer_scopes=peer_scopes,
            ads=ads,
            deliveries=deliveries,
            peer_deliveries=peer_deliveries,
            active_ad_limits=active_limits,
            future_ad_limits=future_limits,
            outcome_reports=outcomes,
            secondary_reports=secondaries,
            ab_test_rows=ab_rows,
            video_segment_metrics=video_segments,
            excluded_post_cutoff_ids=excluded_map,
        )
