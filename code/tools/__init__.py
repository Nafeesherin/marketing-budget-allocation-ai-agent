"""Deterministic analysis and decision tools for the Marketing Budget Allocation Agent."""

from code.tools.ab_analyzer import (
    AnalyzedABComparison,
    ABArmSummary,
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
from code.tools.creative_inspector import (
    CaseCreativeContext,
    CreativeInspector,
    MediaObservation,
    VideoSegmentHighlight,
)
from code.tools.metrics_engine import (
    EvaluatedPlacement,
    PooledDeliveryStats,
    compute_case_metrics,
    evaluate_delivery_group,
    evaluate_secondary_operator,
    pool_deliveries,
)

__all__ = [
    "ABArmSummary",
    "AllocationResult",
    "AnalyzedABComparison",
    "CaseCreativeContext",
    "CreativeInspector",
    "EvaluatedPlacement",
    "MediaObservation",
    "PooledDeliveryStats",
    "VideoSegmentHighlight",
    "allocate_budget",
    "analyze_ab_tests",
    "build_proposed_comparison",
    "compute_case_metrics",
    "detect_test_request",
    "evaluate_delivery_group",
    "evaluate_secondary_operator",
    "evaluate_test_feasibility",
    "pool_deliveries",
    "project_full_budget_alternatives",
    "suggest_ab_test_proposal",
]
