"""Multimodal Creative Inspector connecting ad copy, media assets, and video segments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from code.agent.gemini_client import GeminiAPIError, GeminiClient
from code.config import CREATIVE_CACHE_PATH, DATASET_DIR, redact_secrets
from code.models.schemas import AdVariant, CaseEvidenceBundle, VideoSegmentMetric


_CREATIVE_SYSTEM_PROMPT = (
    "You are a factual marketing creative analyst. Inspect ONLY what is explicitly visible or "
    "audible in the provided image or video asset. Never invent details, timestamps, prices, or claims. "
    "Return valid JSON only."
)


@dataclass(frozen=True)
class MediaObservation:
    """Structured inspection result for one creative asset (or text-only / missing status)."""

    ad_id: str
    campaign_id: str
    ad_source: str
    brand: str
    media_path: str
    media_type: str  # "image" | "video" | "text_only" | "missing"
    status: str  # "inspected" | "cached" | "text_only" | "missing_asset" | "api_unavailable" | "error"
    ad_copy: str | None = None
    cta: str | None = None
    summary: str = ""
    opening_scene: str = ""
    objects_and_scenes: list[str] = field(default_factory=list)
    on_screen_text: list[str] = field(default_factory=list)
    product_placement: str = ""
    cta_elements: str = ""
    key_timestamps: list[dict[str, str]] = field(default_factory=list)
    potential_issues_or_hooks: list[str] = field(default_factory=list)
    error_detail: str = ""


@dataclass(frozen=True)
class VideoSegmentHighlight:
    """Quantitative segment summary from video_segment_metrics linked to an ad/delivery."""

    segment_report_id: str
    delivery_id: str
    ad_id: str
    scope_id: str
    timestamp_range: str
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int
    cta_rate_per_100: float


@dataclass(frozen=True)
class CaseCreativeContext:
    """All creative observations and segment highlights relevant to one case bundle."""

    observations: list[MediaObservation]
    video_highlights: list[VideoSegmentHighlight]
    relevant_scope_links: dict[str, list[str]]  # ad_id -> [scope_id, ...]
    evidence_ids: tuple[str, ...] = ()


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()[:16]


def _classify_media(media_path: str) -> str:
    if not media_path:
        return "text_only"
    ext = Path(media_path).suffix.lower()
    if ext in (".jpg", ".jpeg", ".png", ".webp"):
        return "image"
    if ext in (".mp4", ".mov", ".webm"):
        return "video"
    return "unknown"


class CreativeInspector:
    """Inspects ad copy, images, videos, and video segment metrics with caching and fallbacks."""

    def __init__(
        self,
        gemini_client: GeminiClient | None = None,
        cache_path: Path | None = None,
        dataset_dir: Path | None = None,
    ) -> None:
        self.gemini = gemini_client
        self.cache_path = cache_path or CREATIVE_CACHE_PATH
        self.dataset_dir = dataset_dir or DATASET_DIR
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.is_file():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def inspect_ad_asset(
        self,
        ad: AdVariant,
        *,
        case_id: str,
        segment_windows: list[str] | None = None,
    ) -> MediaObservation:
        """Inspect one ad variant's media asset (or report text-only / missing / unavailable)."""
        media_type = _classify_media(ad.media_path)
        if media_type == "text_only":
            return MediaObservation(
                ad_id=ad.ad_id,
                campaign_id=ad.campaign_id,
                ad_source=ad.ad_source,
                brand=ad.brand,
                media_path="",
                media_type="text_only",
                status="text_only",
                ad_copy=ad.ad_copy,
                cta=ad.cta,
                summary="Text-only ad variant with no attached image or video file.",
            )

        abs_path = (self.dataset_dir / ad.media_path).resolve()
        if not abs_path.is_file():
            return MediaObservation(
                ad_id=ad.ad_id,
                campaign_id=ad.campaign_id,
                ad_source=ad.ad_source,
                brand=ad.brand,
                media_path=ad.media_path,
                media_type="missing",
                status="missing_asset",
                ad_copy=ad.ad_copy,
                cta=ad.cta,
                summary="",
                error_detail=f"Asset file missing on disk: {ad.media_path}",
            )

        model_name = self.gemini.config.creative_model if self.gemini else "none"
        cache_key = f"{ad.media_path}::{_file_digest(abs_path)}::{model_name}"
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            return MediaObservation(
                ad_id=ad.ad_id,
                campaign_id=ad.campaign_id,
                ad_source=ad.ad_source,
                brand=ad.brand,
                media_path=ad.media_path,
                media_type=media_type,
                status="cached",
                ad_copy=ad.ad_copy,
                cta=ad.cta,
                summary=cached.get("summary", ""),
                opening_scene=cached.get("opening_scene", ""),
                objects_and_scenes=list(cached.get("objects_and_scenes", [])),
                on_screen_text=list(cached.get("on_screen_text", [])),
                product_placement=cached.get("product_placement", ""),
                cta_elements=cached.get("cta_elements", ""),
                key_timestamps=list(cached.get("key_timestamps", [])),
                potential_issues_or_hooks=list(cached.get("potential_issues_or_hooks", [])),
            )

        if self.gemini is None or not self.gemini.is_configured():
            return MediaObservation(
                ad_id=ad.ad_id,
                campaign_id=ad.campaign_id,
                ad_source=ad.ad_source,
                brand=ad.brand,
                media_path=ad.media_path,
                media_type=media_type,
                status="api_unavailable",
                ad_copy=ad.ad_copy,
                cta=ad.cta,
                summary="",
                error_detail="Gemini API key is not configured; visual asset not inspected.",
            )

        windows_note = (
            f" Pay special attention to these timestamp windows: {', '.join(segment_windows)}."
            if segment_windows and media_type == "video"
            else ""
        )
        prompt = (
            f"Inspect this {media_type} ad creative for brand '{ad.brand}' (ad_id={ad.ad_id}, "
            f"source={ad.ad_source}). Accompanying copy: {ad.ad_copy!r}. CTA button: {ad.cta!r}."
            f"{windows_note}\n"
            "Return a single JSON object with keys:\n"
            '- "summary": concise factual summary of what is shown\n'
            '- "opening_scene": what appears at the very start (for video) or main focal area (for image)\n'
            '- "objects_and_scenes": list of visible objects, people, settings, counts (e.g., "one cup")\n'
            '- "on_screen_text": list of exact visible text overlays or captions\n'
            '- "product_placement": where/how the product or UI appears\n'
            '- "cta_elements": visible call-to-action or prompt cues\n'
            '- "key_timestamps": list of {"range": "MM:SS–MM:SS", "description": "..."} for video (empty [] for images)\n'
            '- "potential_issues_or_hooks": list of factual creative hooks, bundled offers, or mismatches\n'
        )
        try:
            resp = self.gemini.generate_json(
                system_prompt=_CREATIVE_SYSTEM_PROMPT,
                user_prompt=prompt,
                case_id=case_id,
                call_type="creative_inspection",
                model=self.gemini.config.creative_model,
                media_path=abs_path,
            )
            data = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
            self._cache[cache_key] = data
            self._save_cache()
            return MediaObservation(
                ad_id=ad.ad_id,
                campaign_id=ad.campaign_id,
                ad_source=ad.ad_source,
                brand=ad.brand,
                media_path=ad.media_path,
                media_type=media_type,
                status="inspected",
                ad_copy=ad.ad_copy,
                cta=ad.cta,
                summary=str(data.get("summary", "")),
                opening_scene=str(data.get("opening_scene", "")),
                objects_and_scenes=[str(x) for x in data.get("objects_and_scenes", [])],
                on_screen_text=[str(x) for x in data.get("on_screen_text", [])],
                product_placement=str(data.get("product_placement", "")),
                cta_elements=str(data.get("cta_elements", "")),
                key_timestamps=[dict(x) for x in data.get("key_timestamps", []) if isinstance(x, dict)],
                potential_issues_or_hooks=[str(x) for x in data.get("potential_issues_or_hooks", [])],
            )
        except (GeminiAPIError, OSError, ValueError) as exc:
            return MediaObservation(
                ad_id=ad.ad_id,
                campaign_id=ad.campaign_id,
                ad_source=ad.ad_source,
                brand=ad.brand,
                media_path=ad.media_path,
                media_type=media_type,
                status="error",
                ad_copy=ad.ad_copy,
                cta=ad.cta,
                summary="",
                error_detail=redact_secrets(str(exc)),
            )

    def inspect_case_creatives(
        self,
        bundle: CaseEvidenceBundle,
        *,
        inspect_media: bool = True,
        include_peer_ads: bool = True,
    ) -> CaseCreativeContext:
        """Collect video segment highlights and inspect relevant campaign/peer creative assets."""
        delivery_map = {d.delivery_id: d for d in bundle.deliveries + bundle.peer_deliveries}
        scope_links: dict[str, list[str]] = {}
        for d in bundle.deliveries + bundle.peer_deliveries:
            scope_links.setdefault(d.ad_id, [])
            if d.scope_id not in scope_links[d.ad_id]:
                scope_links[d.ad_id].append(d.scope_id)

        # Build quantitative video segment highlights.
        highlights: list[VideoSegmentHighlight] = []
        windows_by_ad: dict[str, list[str]] = {}
        ev_ids: list[str] = []
        for seg in bundle.video_segment_metrics:
            d = delivery_map.get(seg.delivery_id)
            if d is None:
                continue
            rate = round(((seg.cta_clicks or 0) * 100.0) / seg.playbacks_at_start, 2) if seg.playbacks_at_start > 0 else 0.0
            highlights.append(
                VideoSegmentHighlight(
                    segment_report_id=seg.segment_report_id,
                    delivery_id=seg.delivery_id,
                    ad_id=d.ad_id,
                    scope_id=d.scope_id,
                    timestamp_range=seg.timestamp_range,
                    playbacks_at_start=seg.playbacks_at_start,
                    playbacks_at_end=seg.playbacks_at_end,
                    cta_clicks=seg.cta_clicks or 0,
                    cta_rate_per_100=rate,
                )
            )
            windows_by_ad.setdefault(d.ad_id, [])
            if seg.timestamp_range not in windows_by_ad[d.ad_id]:
                windows_by_ad[d.ad_id].append(seg.timestamp_range)
            ev_ids.append(seg.segment_report_id)

        # Select relevant ad variants (delivered in case, in A/B tests, or peer ads if requested).
        delivered_ad_ids = {d.ad_id for d in bundle.deliveries}
        ab_ad_ids = {
            delivery_map[r.delivery_id].ad_id
            for r in bundle.ab_test_rows
            if r.delivery_id in delivery_map
        }
        relevant_ids = delivered_ad_ids | ab_ad_ids
        if include_peer_ads:
            relevant_ids |= {a.ad_id for a in bundle.ads if a.ad_source == "peer"}

        observations: list[MediaObservation] = []
        for ad in bundle.ads:
            if ad.ad_id not in relevant_ids:
                continue
            ev_ids.append(ad.ad_id)
            if inspect_media:
                obs = self.inspect_ad_asset(
                    ad,
                    case_id=bundle.request.case_id,
                    segment_windows=windows_by_ad.get(ad.ad_id),
                )
            else:
                media_type = _classify_media(ad.media_path)
                obs = MediaObservation(
                    ad_id=ad.ad_id,
                    campaign_id=ad.campaign_id,
                    ad_source=ad.ad_source,
                    brand=ad.brand,
                    media_path=ad.media_path,
                    media_type=media_type,
                    status="text_only" if media_type == "text_only" else "api_unavailable",
                    ad_copy=ad.ad_copy,
                    cta=ad.cta,
                    summary="Media inspection skipped by caller." if media_type != "text_only" else "Text-only ad variant.",
                )
            observations.append(obs)

        return CaseCreativeContext(
            observations=observations,
            video_highlights=highlights,
            relevant_scope_links=scope_links,
            evidence_ids=tuple(dict.fromkeys(ev_ids)),
        )
