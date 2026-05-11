from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


class ReportStorageError(RuntimeError):
    """Raised when report metadata cannot be saved or listed."""


def save_report_json(report_data: dict[str, Any], pdf_path: Path) -> Path:
    json_path = pdf_path.with_suffix(".json")
    logger.info("Saving report JSON: %s", json_path)

    try:
        json_path.write_text(
            json.dumps(report_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.exception("Failed to save report JSON: %s", json_path)
        raise ReportStorageError(f"Не удалось сохранить JSON-аналитику: {exc}") from exc

    logger.info("Report JSON saved successfully: %s", json_path)
    return json_path


def list_generated_reports(reports_dir: Path, limit: int = 10) -> list[Path]:
    if not reports_dir.exists():
        logger.info("Reports directory does not exist yet: %s", reports_dir)
        return []

    try:
        reports = sorted(
            reports_dir.glob("*.pdf"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )[:limit]
    except OSError as exc:
        logger.exception("Failed to list reports in directory: %s", reports_dir)
        raise ReportStorageError(f"Не удалось получить список отчётов: {exc}") from exc

    logger.info("Listed %s recent report(s)", len(reports))
    return reports
