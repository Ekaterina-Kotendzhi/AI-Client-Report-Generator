from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import webbrowser
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
VENV_PYTHON = BASE_DIR / ".venv" / "Scripts" / "python.exe"


def ensure_virtual_environment() -> None:
    if os.environ.get("AI_REPORT_GENERATOR_BOOTSTRAPPED") == "1":
        return

    current_python = Path(sys.executable).resolve()
    if VENV_PYTHON.exists() and current_python != VENV_PYTHON.resolve():
        os.environ["AI_REPORT_GENERATOR_BOOTSTRAPPED"] = "1"
        completed = subprocess.run([str(VENV_PYTHON), str(BASE_DIR / "main.py"), *sys.argv[1:]], check=False)
        raise SystemExit(completed.returncode)


ensure_virtual_environment()

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_from_directory, url_for

from utils.ai_processor import AIProcessingError, process_dialog_with_ai
from utils.logging_config import setup_logging
from utils.pdf_generator import PDFGenerationError, generate_pdf_report
from utils.report_storage import ReportStorageError, list_generated_reports, save_report_json


REPORTS_DIR = BASE_DIR / "reports"
logger = logging.getLogger(__name__)
MENU = """
==============================
 AI Client Report Generator
==============================
1. Создать отчёт из TXT-файла
2. Ввести диалог вручную
3. Открыть веб-интерфейс
4. Показать последние отчёты
0. Выход
"""


@dataclass(frozen=True)
class ReportResult:
    pdf_path: Path
    json_path: Path


def read_transcript_from_file(file_path: str) -> str:
    path = Path(file_path).expanduser().resolve()
    logger.info("Reading transcript from file: %s", path)

    if not path.exists():
        logger.warning("Transcript file does not exist: %s", path)
        raise FileNotFoundError(f"Файл не найден: {path}")

    if not path.is_file():
        logger.warning("Transcript path is not a file: %s", path)
        raise ValueError(f"Указанный путь не является файлом: {path}")

    try:
        transcript = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError as exc:
        logger.exception("Failed to decode transcript file as UTF-8: %s", path)
        raise ValueError("Не удалось прочитать файл как UTF-8. Сохраните транскрибацию в кодировке UTF-8.") from exc
    except OSError as exc:
        logger.exception("Failed to read transcript file: %s", path)
        raise ValueError(f"Не удалось прочитать файл: {exc}") from exc

    logger.info("Transcript file read successfully. Length: %s characters", len(transcript))
    return transcript


def read_transcript_manually() -> str:
    logger.info("Manual transcript input started")
    print("\nВставьте транскрибацию диалога.")
    print("Когда закончите, введите END на новой строке и нажмите Enter.\n")

    lines: list[str] = []
    while True:
        line = input()
        if line.strip().upper() == "END":
            break
        lines.append(line)

    transcript = "\n".join(lines).strip()
    logger.info("Manual transcript input completed. Length: %s characters", len(transcript))
    return transcript


def create_report(transcript: str) -> ReportResult:
    if not transcript:
        logger.warning("Report creation rejected empty transcript")
        raise ValueError("Транскрибация пустая.")

    logger.info("Report creation started")
    report_data = process_dialog_with_ai(transcript)
    logger.info("AI report data prepared")

    pdf_path = generate_pdf_report(report_data, output_dir=REPORTS_DIR)
    logger.info("PDF report saved: %s", pdf_path)

    json_path = save_report_json(report_data, pdf_path)
    logger.info("Report creation completed. PDF: %s, JSON: %s", pdf_path, json_path)

    return ReportResult(pdf_path=pdf_path, json_path=json_path)


def print_report_result(result: ReportResult) -> None:
    print(f"\nPDF-отчёт создан: {result.pdf_path}")
    print(f"JSON-аналитика сохранена: {result.json_path}\n")


def print_recent_reports() -> None:
    logger.info("Printing recent reports")
    reports = list_generated_reports(REPORTS_DIR)
    if not reports:
        print("\nПока нет созданных PDF-отчётов.\n")
        return

    print("\nПоследние отчёты:")
    for index, report_path in enumerate(reports, start=1):
        print(f"{index}. {report_path}")
    print()


def create_app() -> Flask:
    app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
    logger.info("Flask app created")

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/")
    def create_report_from_form():
        logger.info("Web form report request received")
        transcript = str(request.form.get("transcript", "")).strip()
        uploaded_file = request.files.get("transcript_file")

        if uploaded_file and uploaded_file.filename:
            logger.info("Reading uploaded transcript file: %s", uploaded_file.filename)
            try:
                transcript = uploaded_file.read().decode("utf-8").strip()
            except UnicodeDecodeError:
                logger.exception("Uploaded transcript file is not valid UTF-8")
                return render_template("index.html", error="Файл должен быть в кодировке UTF-8."), 400

        if not transcript:
            logger.warning("Web form report request rejected: empty transcript")
            return render_template("index.html", error="Введите текст диалога или загрузите TXT-файл."), 400

        try:
            result = create_report(transcript)
        except (AIProcessingError, PDFGenerationError, ReportStorageError, ValueError) as exc:
            logger.warning("Web form report request failed: %s", exc)
            return render_template("index.html", error=str(exc)), 500
        except Exception:
            logger.exception("Unexpected web form report error")
            return render_template("index.html", error="Неожиданная ошибка при создании отчёта. Подробности записаны в logs/app.log."), 500

        logger.info("Web form report request completed successfully")
        return render_template(
            "index.html",
            success="Детальный отчёт успешно создан.",
            report_path=f"reports/{result.pdf_path.name}",
            report_url=url_for("download_report", filename=result.pdf_path.name),
            json_path=f"reports/{result.json_path.name}",
            json_url=url_for("download_report", filename=result.json_path.name),
        )

    @app.get("/reports/<path:filename>")
    def download_report(filename: str):
        logger.info("Report download requested: %s", filename)
        return send_from_directory(REPORTS_DIR, filename, as_attachment=True)

    @app.post("/reports")
    def reports_endpoint():
        logger.info("API report request received")
        payload = request.get_json(silent=True) or {}
        transcript = str(payload.get("transcript", "")).strip()

        if not transcript:
            logger.warning("API report request rejected: empty transcript")
            return jsonify({"error": "Поле 'transcript' обязательно."}), 400

        try:
            result = create_report(transcript)
        except (AIProcessingError, PDFGenerationError, ReportStorageError, ValueError) as exc:
            logger.warning("API report request failed: %s", exc)
            return jsonify({"error": str(exc)}), 500
        except Exception:
            logger.exception("Unexpected API report error")
            return jsonify({"error": "Неожиданная ошибка при создании отчёта. Подробности записаны в logs/app.log."}), 500

        logger.info("API report request completed successfully")
        return jsonify(
            {
                "message": "Детальный отчёт успешно создан",
                "pdf_path": str(result.pdf_path),
                "json_path": str(result.json_path),
            }
        )

    return app


def run_web_interface(host: str, port: int, open_browser: bool = True) -> None:
    app = create_app()
    url = f"http://{host}:{port}"
    logger.info("Starting web interface at %s", url)
    print(f"\nВеб-интерфейс запущен: {url}")
    print("Для остановки нажмите Ctrl+C.\n")

    if open_browser:
        webbrowser.open(url)

    app.run(host=host, port=port)


def run_cli_menu(host: str, port: int) -> None:
    while True:
        print(MENU)
        choice = input("Выберите действие: ").strip()
        logger.info("CLI menu choice: %s", choice)

        try:
            if choice == "1":
                file_path = input("Путь к TXT-файлу: ").strip().strip('"')
                print_report_result(create_report(read_transcript_from_file(file_path)))
            elif choice == "2":
                print_report_result(create_report(read_transcript_manually()))
            elif choice == "3":
                run_web_interface(host=host, port=port)
                return
            elif choice == "4":
                print_recent_reports()
            elif choice == "0":
                print("Работа завершена.")
                return
            else:
                print("Неизвестная команда. Выберите пункт меню от 0 до 4.")
        except (AIProcessingError, PDFGenerationError, ReportStorageError, FileNotFoundError, ValueError) as exc:
            logger.warning("CLI operation failed: %s", exc)
            print(f"\nОшибка: {exc}\n")
        except KeyboardInterrupt:
            logger.info("CLI interrupted by user")
            print("\nРабота прервана пользователем.")
            return
        except Exception:
            logger.exception("Unexpected CLI operation error")
            print("\nНеожиданная ошибка. Подробности записаны в logs/app.log.\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Client Report Generator")
    parser.add_argument(
        "-f",
        "--file",
        help="Путь к текстовому файлу с транскрибацией диалога.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Запустить Flask API вместо CLI-режима.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host для Flask API.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port для Flask API.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Не открывать браузер автоматически при запуске веб-интерфейса.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv(BASE_DIR / ".env")
    log_path = setup_logging(BASE_DIR)
    logger.info("Application started. Log file: %s", log_path)

    args = parse_args()
    logger.info("Parsed CLI arguments: serve=%s, file=%s, host=%s, port=%s", args.serve, bool(args.file), args.host, args.port)

    if args.serve:
        try:
            run_web_interface(host=args.host, port=args.port, open_browser=not args.no_browser)
            return
        except KeyboardInterrupt:
            logger.info("Web interface stopped by user")
            print("\nВеб-интерфейс остановлен.")
            return
        except Exception:
            logger.exception("Unexpected web interface error")
            print("Неожиданная ошибка веб-интерфейса. Подробности записаны в logs/app.log.")
            raise SystemExit(1)

    try:
        if args.file:
            result = create_report(read_transcript_from_file(args.file))
        else:
            run_cli_menu(host=args.host, port=args.port)
            return
    except (AIProcessingError, PDFGenerationError, ReportStorageError, FileNotFoundError, ValueError) as exc:
        logger.warning("Application command failed: %s", exc)
        print(f"Ошибка: {exc}")
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        print("\nРабота прервана пользователем.")
        raise SystemExit(130)
    except Exception as exc:
        logger.exception("Unexpected application error")
        print("Неожиданная ошибка. Подробности записаны в logs/app.log.")
        raise SystemExit(1) from exc

    print_report_result(result)
    logger.info("Application finished successfully")


if __name__ == "__main__":
    main()
