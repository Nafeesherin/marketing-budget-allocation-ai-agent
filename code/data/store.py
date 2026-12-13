"""Read-only loaders for CSV requests, Markdown campaign briefs, SQLite DBs, and output CSV."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Iterable

from code.config import (
    CAMPAIGN_BRIEFS_DIR,
    MARKETING_REQUESTS_CSV,
    OUTPUT_CSV_COLUMNS,
    SAMPLE_MARKETING_REQUESTS_CSV,
    SAMPLE_OUTPUT_CSV,
    SQLITE_DB_FILES,
)
from code.models.schemas import CampaignBrief, CampaignPlanRow, MarketingRequest

_CAMPAIGN_ID_RE = re.compile(r"`(campaign_\d+)`")


def _extract_markdown_section(raw: str, heading: str) -> str:
    """Return text under a level-2 Markdown heading, or empty string if absent."""
    pattern = rf"^##\s+{re.escape(heading)}\s*\n(.*?)(?=^##\s+|\Z)"
    match = re.search(pattern, raw, flags=re.MULTILINE | re.DOTALL)
    return match.group(1).strip() if match else ""


def _extract_bullet_field(section: str, label: str) -> str:
    """Extract text following '- **Label** ...' inside a brief section."""
    pattern = rf"^-\s+\*\*{re.escape(label)}\*\*\s*(.+)$"
    match = re.search(pattern, section, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def _parse_campaign_brief(path: Path) -> CampaignBrief:
    """Parse one campaign brief Markdown file into a CampaignBrief model."""
    raw = path.read_text(encoding="utf-8")
    id_match = _CAMPAIGN_ID_RE.search(raw)
    if not id_match:
        raise ValueError(f"Missing campaign_id in brief: {path}")

    first_line = raw.splitlines()[0].lstrip("#").strip() if raw else path.stem
    about = _extract_markdown_section(raw, "What the campaign is about")
    success_section = _extract_markdown_section(raw, "Success criteria")
    budget_section = _extract_markdown_section(raw, "Budget")

    return CampaignBrief(
        campaign_id=id_match.group(1),
        title=first_line,
        file_path=str(path),
        about=about,
        primary_metric_text=_extract_bullet_field(success_section, "Primary metric"),
        qualifying_outcome_text=_extract_bullet_field(success_section, "Qualifying outcome"),
        budget_text=budget_section,
        raw_markdown=raw,
    )


class DatasetStore:
    """Provides read-only access to CSVs, campaign briefs, and all 8 SQLite databases."""

    def __init__(
        self,
        db_files: dict[str, Path] | None = None,
        briefs_dir: Path | None = None,
    ) -> None:
        self.db_files: dict[str, Path] = db_files or dict(SQLITE_DB_FILES)
        self.briefs_dir: Path = briefs_dir or CAMPAIGN_BRIEFS_DIR
        self._connections: dict[str, sqlite3.Connection] = {}
        self._briefs_by_id: dict[str, CampaignBrief] | None = None

    def get_connection(self, db_name: str) -> sqlite3.Connection:
        """Open and cache a read-only SQLite connection for the requested database."""
        if db_name not in self.db_files:
            raise KeyError(f"Unknown SQLite database name: {db_name}")
        if db_name not in self._connections:
            db_path = self.db_files[db_name].resolve()
            if not db_path.exists():
                raise FileNotFoundError(f"SQLite database not found: {db_path}")
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            self._connections[db_name] = conn
        return self._connections[db_name]

    def close(self) -> None:
        """Close all cached SQLite connections."""
        for conn in self._connections.values():
            conn.close()
        self._connections.clear()

    def __enter__(self) -> "DatasetStore":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def load_requests(self, csv_path: Path | None = None) -> list[MarketingRequest]:
        """Load and validate marketing requests from CSV."""
        path = csv_path or MARKETING_REQUESTS_CSV
        with path.open(encoding="utf-8", newline="") as handle:
            return [MarketingRequest.model_validate(row) for row in csv.DictReader(handle)]

    def load_sample_requests(self) -> list[MarketingRequest]:
        """Load and validate the 37 sample marketing requests."""
        return self.load_requests(SAMPLE_MARKETING_REQUESTS_CSV)

    def load_sample_outputs(self) -> list[CampaignPlanRow]:
        """Load and validate the 37 worked plans from sample_output.csv."""
        with SAMPLE_OUTPUT_CSV.open(encoding="utf-8", newline="") as handle:
            return [CampaignPlanRow.from_csv_dict(row) for row in csv.DictReader(handle)]

    def load_briefs(self) -> dict[str, CampaignBrief]:
        """Load and index all campaign briefs by campaign_id."""
        if self._briefs_by_id is None:
            briefs: dict[str, CampaignBrief] = {}
            for md_path in sorted(self.briefs_dir.glob("*.md")):
                brief = _parse_campaign_brief(md_path)
                briefs[brief.campaign_id] = brief
            self._briefs_by_id = briefs
        return self._briefs_by_id

    def get_brief(self, campaign_id: str) -> CampaignBrief:
        """Return the CampaignBrief for a campaign_id."""
        briefs = self.load_briefs()
        if campaign_id not in briefs:
            raise KeyError(f"Campaign brief not found for {campaign_id}")
        return briefs[campaign_id]


def write_output_csv(rows: Iterable[CampaignPlanRow], output_path: Path) -> int:
    """Write validated CampaignPlanRow records to UTF-8 LF CSV with exact output contract header."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(OUTPUT_CSV_COLUMNS),
            lineterminator="\n",
        )
        writer.writeheader()
        for plan in rows:
            writer.writerow(plan.to_csv_dict())
            count += 1
    return count
