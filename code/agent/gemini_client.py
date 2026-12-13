"""Resilient Gemini API client supporting text, JSON, and multimodal image/video calls."""

from __future__ import annotations

import base64
import json
import mimetypes
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from code.config import GeminiRuntimeConfig, MODEL_PRICING_PER_1M, redact_secrets


class GeminiAPIError(RuntimeError):
    """Raised when Gemini API returns an unrecoverable error or is unconfigured."""


@dataclass(frozen=True)
class UsageRecord:
    """Token and latency metadata for one Gemini API call."""

    case_id: str
    call_type: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float


@dataclass
class UsageTracker:
    """Aggregates model calls, token counts, and estimated cost across a run."""

    records: list[UsageRecord] = field(default_factory=list)

    def add(self, record: UsageRecord) -> None:
        self.records.append(record)

    def summary_by_model(self) -> dict[str, dict[str, Any]]:
        grouped: dict[str, dict[str, Any]] = {}
        for r in self.records:
            bucket = grouped.setdefault(
                r.model,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += r.input_tokens
            bucket["output_tokens"] += r.output_tokens
            bucket["total_tokens"] += r.total_tokens
            bucket["estimated_cost_usd"] += r.estimated_cost_usd
        return grouped


@dataclass(frozen=True)
class GeminiResponse:
    """Parsed response from a Gemini generateContent call."""

    text: str
    parsed_json: dict[str, Any] | list[Any] | None
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    estimated_cost_usd: float


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.30, 2.50))
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000.0


def _strip_json_fences(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    return txt


class GeminiClient:
    """Calls Gemini generateContent over REST (or google-genai) with retries and key redaction."""

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    _UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
    _INLINE_MAX_BYTES = 14 * 1024 * 1024

    def __init__(
        self,
        config: GeminiRuntimeConfig | None = None,
        tracker: UsageTracker | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or GeminiRuntimeConfig()
        self.tracker = tracker or UsageTracker()
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(timeout=self.config.timeout_seconds)

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def is_configured(self) -> bool:
        """Return True if a non-empty Gemini API key is available."""
        return bool(self.config.get_api_key())

    def _require_key(self) -> str:
        key = self.config.get_api_key()
        if not key:
            raise GeminiAPIError("GEMINI_API_KEY is not configured in .env or environment.")
        return key

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        case_id: str,
        call_type: str,
        model: str | None = None,
        media_path: Path | None = None,
    ) -> GeminiResponse:
        """Call Gemini and parse a JSON response, retrying transient HTTP errors."""
        parts: list[dict[str, Any]] = []
        if media_path is not None:
            parts.append(self._prepare_media_part(media_path))
        parts.append({"text": user_prompt})

        target_model = model or self.config.model
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "responseMimeType": "application/json",
            },
        }
        return self._post_generate_content(
            model=target_model,
            payload=payload,
            case_id=case_id,
            call_type=call_type,
            expect_json=True,
        )

    def _prepare_media_part(self, media_path: Path) -> dict[str, Any]:
        if not media_path.is_file():
            raise FileNotFoundError(f"Media file not found: {media_path}")
        mime_type, _ = mimetypes.guess_type(str(media_path))
        if not mime_type:
            mime_type = "video/mp4" if media_path.suffix.lower() == ".mp4" else "image/jpeg"

        size_bytes = media_path.stat().st_size
        if size_bytes <= self._INLINE_MAX_BYTES:
            encoded = base64.b64encode(media_path.read_bytes()).decode("ascii")
            return {"inlineData": {"mimeType": mime_type, "data": encoded}}

        # Larger assets use the Gemini Files API.
        file_uri = self._upload_via_files_api(media_path, mime_type)
        return {"fileData": {"mimeType": mime_type, "fileUri": file_uri}}

    def _upload_via_files_api(self, media_path: Path, mime_type: str) -> str:
        api_key = self._require_key()
        headers = {
            "x-goog-api-key": api_key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(media_path.stat().st_size),
            "X-Goog-Upload-Header-Content-Type": mime_type,
            "Content-Type": "application/json",
        }
        start_resp = self._http.post(
            self._UPLOAD_URL,
            headers=headers,
            json={"file": {"displayName": media_path.name}},
        )
        start_resp.raise_for_status()
        upload_url = start_resp.headers["x-goog-upload-url"]

        put_resp = self._http.post(
            upload_url,
            headers={
                "Content-Length": str(media_path.stat().st_size),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            content=media_path.read_bytes(),
        )
        put_resp.raise_for_status()
        file_info = put_resp.json().get("file", {})
        file_uri = file_info.get("uri")
        file_name = file_info.get("name")
        if not file_uri:
            raise GeminiAPIError("Files API did not return a file URI.")

        # Poll until ACTIVE for video processing.
        state = file_info.get("state", "ACTIVE")
        attempts = 0
        while state == "PROCESSING" and attempts < 20:
            time.sleep(1.5)
            poll = self._http.get(
                f"{self._BASE_URL}/{file_name}",
                headers={"x-goog-api-key": api_key},
            )
            poll.raise_for_status()
            state = poll.json().get("state", "ACTIVE")
            attempts += 1
        if state != "ACTIVE":
            raise GeminiAPIError(f"Uploaded media did not become ACTIVE (state={state}).")
        return str(file_uri)

    def _post_generate_content(
        self,
        *,
        model: str,
        payload: dict[str, Any],
        case_id: str,
        call_type: str,
        expect_json: bool,
    ) -> GeminiResponse:
        api_key = self._require_key()
        url = f"{self._BASE_URL}/models/{model}:generateContent"
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }

        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._http.post(url, headers=headers, json=payload)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Transient Gemini HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                body = resp.json()
                candidates = body.get("candidates") or []
                if not candidates:
                    raise GeminiAPIError("Gemini response contained no candidates.")
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if "text" in p).strip()

                usage = body.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount", 0))
                out_tok = int(usage.get("candidatesTokenCount", 0))
                tot_tok = int(usage.get("totalTokenCount", in_tok + out_tok))
                cost = _estimate_cost(model, in_tok, out_tok)

                parsed_json: dict[str, Any] | list[Any] | None = None
                if expect_json:
                    cleaned = _strip_json_fences(text)
                    parsed_json = json.loads(cleaned)

                self.tracker.add(
                    UsageRecord(
                        case_id=case_id,
                        call_type=call_type,
                        model=model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=tot_tok,
                        latency_ms=round(latency_ms, 2),
                        estimated_cost_usd=cost,
                    )
                )
                return GeminiResponse(
                    text=text,
                    parsed_json=parsed_json,
                    model=model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    total_tokens=tot_tok,
                    latency_ms=round(latency_ms, 2),
                    estimated_cost_usd=cost,
                )
            except (httpx.HTTPError, json.JSONDecodeError, GeminiAPIError) as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(min(2.0 ** (attempt - 1), 8.0))
                else:
                    break

        safe_msg = redact_secrets(str(last_error))
        raise GeminiAPIError(f"Gemini API call failed after {self.config.max_retries} attempts: {safe_msg}")
