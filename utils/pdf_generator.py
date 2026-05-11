from __future__ import annotations

import os
import sys
import logging
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape


BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
DEFAULT_TEMPLATE = "report_template.html"
logger = logging.getLogger(__name__)


class PDFGenerationError(RuntimeError):
    """Raised when HTML rendering or PDF generation fails."""


@contextmanager
def _suppress_native_stderr():
    original_stderr_fd = os.dup(2)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)

    try:
        sys.stderr.flush()
        os.dup2(devnull_fd, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(original_stderr_fd, 2)
        os.close(original_stderr_fd)
        os.close(devnull_fd)


def _get_environment() -> Environment:
    return Environment(
        loader=FileSystemLoader(TEMPLATES_DIR),
        autoescape=select_autoescape(("html", "xml")),
    )


def render_report_html(report_data: dict[str, Any], template_name: str = DEFAULT_TEMPLATE) -> str:
    logger.info("Rendering report HTML with template: %s", template_name)

    try:
        template = _get_environment().get_template(template_name)
        html = template.render(
            report=report_data,
            generated_at=datetime.now().strftime("%d.%m.%Y %H:%M"),
        )
    except Exception as exc:
        logger.exception("Failed to render report HTML")
        raise PDFGenerationError(f"Ошибка рендера HTML-шаблона: {exc}") from exc

    logger.info("Report HTML rendered successfully")
    return html


def generate_pdf_report(
    report_data: dict[str, Any],
    output_dir: Path | str,
    template_name: str = DEFAULT_TEMPLATE,
) -> Path:
    output_path = Path(output_dir)

    file_name = f"report_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.pdf"
    report_path = output_path / file_name
    logger.info("Starting PDF generation: %s", report_path)

    try:
        output_path.mkdir(parents=True, exist_ok=True)
        html = render_report_html(report_data, template_name=template_name)

        with _suppress_native_stderr():
            from weasyprint import HTML

            HTML(string=html, base_url=str(BASE_DIR)).write_pdf(str(report_path))
    except Exception as exc:
        logger.exception("Failed to generate PDF report: %s", report_path)
        raise PDFGenerationError(f"Ошибка генерации PDF: {exc}") from exc

    logger.info("PDF report generated successfully: %s", report_path)
    return report_path
