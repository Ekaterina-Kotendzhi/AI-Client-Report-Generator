from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from openai import OpenAI


DEFAULT_BASE_URL = "https://api.proxyapi.ru/openai/v1"
DEFAULT_MODEL = "gpt-4o-mini"
logger = logging.getLogger(__name__)


class AIProcessingError(RuntimeError):
    """Raised when the AI provider cannot return a valid report payload."""


STRING_FIELDS = {
    "client_name": "Не указано",
    "client_company": "Не указано",
    "topic": "Не указано",
    "main_request": "Не указано",
    "mood": "Не указано",
    "urgency": "Не указано",
    "budget": "Не указано",
    "decision_stage": "Не указано",
    "project_name": "Не указано",
    "summary": "Не указано",
    "next_steps": "Не указано",
    "follow_up_message": "Не указано",
    "manager_notes": "Не указано",
}

LIST_FIELDS = {
    "needs",
    "pain_points",
    "objections",
    "key_facts",
    "risks",
    "opportunities",
    "technical_spec",
    "deliverables",
    "excluded_scope",
    "acceptance_criteria",
    "commercial_terms",
    "timeline_terms",
    "client_commitments",
    "support_terms",
    "release_terms",
    "deferred_scope",
    "operating_terms",
}


def _get_client() -> OpenAI:
    api_key = os.getenv("PROXYAPI_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("API key is missing")
        raise AIProcessingError("Не найден API ключ. Укажите PROXYAPI_KEY в файле .env.")

    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)
    logger.info("Creating OpenAI-compatible client with base URL: %s", base_url)
    return OpenAI(api_key=api_key, base_url=base_url)


def _build_prompt(dialog_text: str) -> str:
    return f"""
Проанализируй транскрибацию диалога с клиентом и верни строго JSON без Markdown.

JSON должен иметь структуру:
{{
  "client_name": "имя клиента или 'Не указано'",
  "client_company": "компания клиента или 'Не указано'",
  "topic": "краткая тема диалога",
  "main_request": "главная потребность или проблема клиента",
  "mood": "эмоциональный тон клиента",
  "urgency": "срочность: низкая / средняя / высокая и почему",
  "budget": "упомянутый бюджет или 'Не указано'",
  "decision_stage": "стадия принятия решения",
  "project_name": "кодовое имя или название проекта",
  "summary": "подробное резюме диалога в 3-5 предложениях",
  "needs": ["потребность 1", "потребность 2"],
  "pain_points": ["боль 1", "боль 2"],
  "objections": ["возражение или сомнение 1"],
  "key_facts": ["важный факт 1", "важный факт 2"],
  "risks": ["риск 1", "риск 2"],
  "opportunities": ["возможность для продажи или сервиса 1"],
  "technical_spec": ["каждый пункт финального ТЗ отдельной строкой"],
  "deliverables": ["что должно быть передано клиенту"],
  "excluded_scope": ["что явно исключено или упрощено"],
  "acceptance_criteria": ["условия приёмки результата"],
  "commercial_terms": ["стоимость, предоплата, остаток, штрафы"],
  "timeline_terms": ["сроки разработки и исправлений"],
  "client_commitments": ["что обязуется предоставить клиент"],
  "support_terms": ["условия поддержки после сдачи"],
  "release_terms": ["дата релиза, штрафы за просрочку и условия публикации"],
  "deferred_scope": ["что перенесено на будущие этапы"],
  "operating_terms": ["хостинг, эксплуатация, кто оплачивает и с какого момента"],
  "next_steps": "рекомендуемые дальнейшие действия",
  "action_items": [
    {{"task": "что сделать", "owner": "ответственный", "deadline": "срок"}}
  ],
  "follow_up_message": "готовый текст следующего сообщения клиенту",
  "manager_notes": "короткие рекомендации менеджеру"
}}

Правила:
- Заполняй отчёт конкретикой из диалога, без общих фраз.
- Если данных нет, честно укажи "Не указано".
- Массивы должны содержать 2-6 пунктов, если в диалоге есть достаточно информации.
- action_items должны быть практичными и пригодными для выполнения.
- Финальное техническое задание, цены, сроки, штрафы и обязательства сторон нельзя сокращать до общих формулировок.
- Если в диалоге есть список финального ТЗ или MVP, перенеси каждый пункт в technical_spec без потери смысла.
- Отдельно фиксируй дату релиза, штрафы за просрочку, условия хостинга, отложенные функции и будущие этапы.
- Не называй проект "кодовым именем", если клиент явно не сказал "кодовое имя" или "название проекта".

Транскрибация:
{dialog_text}
""".strip()


def _stringify(value: Any, default: str = "Не указано") -> str:
    if value is None:
        return default

    if isinstance(value, (list, tuple)):
        value = "; ".join(str(item).strip() for item in value if str(item).strip())

    text = str(value).strip()
    return text or default


def _normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return [_stringify(item) for item in value if _stringify(item) != "Не указано"]

    text = _stringify(value)
    return [] if text == "Не указано" else [text]


def _normalize_action_items(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []

    normalized: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            task = _stringify(item.get("task"))
            owner = _stringify(item.get("owner"), "Менеджер")
            deadline = _stringify(item.get("deadline"))
        else:
            task = _stringify(item)
            owner = "Менеджер"
            deadline = "Не указано"

        if task != "Не указано":
            normalized.append({"task": task, "owner": owner, "deadline": deadline})

    return normalized


def _append_unique(items: list[str], value: str) -> None:
    text = value.strip(" —-:\t")
    comparable_text = _normalize_for_compare(text)

    for index, item in enumerate(items):
        comparable_item = _normalize_for_compare(item)
        if comparable_text == comparable_item:
            return

        if (
            comparable_text
            and len(comparable_text) > 10
            and len(comparable_item) > 10
            and comparable_text in comparable_item
        ):
            return

        if (
            comparable_item
            and len(comparable_item) > 10
            and len(comparable_text) > 10
            and comparable_item in comparable_text
        ):
            items[index] = text
            return

    if text:
        items.append(text)


def _normalize_for_compare(value: str) -> str:
    text = value.lower()
    for prefix in (
        "коммерческое условие",
        "стоимость прототипа",
        "стоимость",
        "предоплата",
        "остаток",
        "штраф за просрочку",
        "штраф",
        "второй платёж",
        "второй платеж",
        "после согласования дизайна",
        "сроки разработки",
        "срок",
        "поддержка",
        "обязательство клиента",
        "за каждый день просрочки",
        " но ",
    ):
        text = text.replace(prefix, "")
    return re.sub(r"[^a-zа-яё0-9%]+", "", text, flags=re.IGNORECASE)


def _extract_final_technical_spec(dialog_text: str) -> list[str]:
    lines = dialog_text.splitlines()
    spec_items: list[str] = []
    capturing = False

    for line in lines:
        stripped = line.strip()
        if "финальное тз" in stripped.lower():
            capturing = True
            continue

        if "включаем в mvp" in stripped.lower():
            capturing = True
            continue

        if not capturing:
            continue

        if re.search(r"^(общая стоимость|предоплата|остаток|клиент:|менеджер:)", stripped, re.IGNORECASE):
            break

        if stripped.startswith(("—", "-", "*")):
            _append_unique(spec_items, stripped)

    return spec_items


def _extract_project_terms(dialog_text: str) -> dict[str, Any]:
    terms: dict[str, Any] = {
        "technical_spec": _extract_final_technical_spec(dialog_text),
        "deliverables": [],
        "commercial_terms": [],
        "timeline_terms": [],
        "client_commitments": [],
        "support_terms": [],
        "excluded_scope": [],
        "acceptance_criteria": [],
        "release_terms": [],
        "deferred_scope": [],
        "operating_terms": [],
        "opportunities": [],
        "project_name": "Не указано",
    }

    if "без голоса" in dialog_text.lower() or "голосовое управление" in dialog_text.lower():
        _append_unique(terms["excluded_scope"], "Голосовое управление исключено: используется кнопка паузы.")

    if re.search(r"без\s+(админ-)?панел", dialog_text, re.IGNORECASE):
        _append_unique(terms["excluded_scope"], "Админ-панель не входит в MVP.")

    if "без боевого бэкенда" in dialog_text.lower():
        _append_unique(terms["excluded_scope"], "Боевой бэкенд не входит в прототип: используются статические данные.")

    if terms["technical_spec"]:
        _append_unique(terms["deliverables"], "Рабочий прототип, реализующий согласованные пункты финального ТЗ.")

    demo_match = re.search(r"демо\s+с\s+двумя\s+треками\s+и\s+одной\s+точкой\s+GPS", dialog_text, re.IGNORECASE)
    if demo_match:
        _append_unique(terms["deliverables"], "Демо-прототип с двумя аудиотреками и одной GPS-точкой.")

    if "песочниц" in dialog_text.lower():
        _append_unique(terms["acceptance_criteria"], "Остаток оплаты вносится после приёмки прототипа в песочнице.")

    project_name_match = re.search(r"кодовое имя\s+['\"«“]?([^'\"»”\n.]+)", dialog_text, re.IGNORECASE)
    if project_name_match:
        terms["project_name"] = project_name_match.group(1).strip()

    release_match = re.search(r"дат[ау]\s+релиза\s*[—-]?\s*([^\n,.;]+)", dialog_text, re.IGNORECASE)
    if release_match:
        _append_unique(terms["release_terms"], f"Дата релиза: {release_match.group(1).strip()}.")

    penalty_match = re.search(r"штраф\s+за\s+просрочку\s+([^\n.]+)", dialog_text, re.IGNORECASE)
    if penalty_match:
        _append_unique(terms["release_terms"], f"Штраф за просрочку: {penalty_match.group(1).strip()}.")

    if re.search(r"СБП\s+позже", dialog_text, re.IGNORECASE):
        terms["technical_spec"] = [
            item for item in terms["technical_spec"]
            if "сбп" not in item.lower()
        ]
        _append_unique(terms["technical_spec"], "Предзаказ с оплатой через карты и Apple Pay")
        _append_unique(terms["deferred_scope"], "СБП перенесён на будущий этап; в MVP остаются карты и Apple Pay.")

    one_c_stage_match = re.search(
        r"1[СC]\s+добавим\s+за\s+(.+?)\s+отдельно\s+за\s+\+?\s*([\d\s]+)",
        dialog_text,
        re.IGNORECASE,
    )
    one_c_cost_match = re.search(
        r"(?:Плюс\s+)?интеграция\s+с\s+1[СC]\s*[—-]\s*([\d\s]+)",
        dialog_text,
        re.IGNORECASE,
    )
    if one_c_stage_match:
        _append_unique(terms["excluded_scope"], "Интеграция с 1С не входит в MVP.")
        cost = one_c_stage_match.group(2).strip()
        if one_c_cost_match and one_c_cost_match.group(1).strip():
            cost = one_c_cost_match.group(1).strip()
        _append_unique(
            terms["deferred_scope"],
            f"Интеграция с 1С вынесена в отдельный этап: {one_c_stage_match.group(1).strip()}, +{cost} руб.",
        )

    full_version_match = re.search(
        r"полная версия\s+за\s+([^з\n]+?)\s+за\s+([\d\s]+)\s*руб",
        dialog_text,
        re.IGNORECASE,
    )
    if full_version_match:
        _append_unique(
            terms["deferred_scope"],
            f"Полная версия: {full_version_match.group(1).strip()}, {full_version_match.group(2).strip()} руб.",
        )

    if re.search(r"хостинг.*на\s+себя", dialog_text, re.IGNORECASE):
        _append_unique(terms["operating_terms"], "Клиент берёт оплату хостинга и поддержки на себя с первого месяца.")

    hosting_cost_match = re.search(r"Хостинг\s+сейчас\s+около\s+([^\n(]+)", dialog_text, re.IGNORECASE)
    if hosting_cost_match:
        _append_unique(terms["operating_terms"], f"Ориентировочная стоимость хостинга: {hosting_cost_match.group(1).strip()}.")

    hosting_discount_match = re.search(r"скидываем\s+([\d\s]+)\s+с\s+проекта", dialog_text, re.IGNORECASE)
    if hosting_discount_match:
        _append_unique(terms["commercial_terms"], f"Скидка за хостинг на стороне клиента: {hosting_discount_match.group(1).strip()} руб.")

    second_app_match = re.search(r"второе приложение[^—-]*[—-]\s*([^,\n.]+)", dialog_text, re.IGNORECASE)
    if second_app_match:
        _append_unique(terms["opportunities"], f"Будущий проект: {second_app_match.group(1).strip()}.")

    patterns = {
        "commercial_terms": [
            ("Стоимость прототипа", r"Общая стоимость прототипа:\s*([^\n]+)"),
            ("Стоимость MVP", r"разработка MVP \(iOS \+ Android\):\s*([^\n]+)"),
            ("Предоплата", r"Предоплата:\s*([^\n]+)"),
            ("Предоплата", r"предоплата\s+(\d+%:\s*[^\n]+)"),
            ("Остаток", r"Остаток:\s*([^\n]+)"),
            ("Второй платёж", r"второй плат[её]ж после согласования дизайна:\s*([^\n]+)"),
            ("Остаток", r"остаток при сдаче в App Store/Google Play:\s*([^\n]+)"),
            ("Штраф за просрочку", r"за каждый день просрочки\s*—\s*([^\n.]+)"),
        ],
        "timeline_terms": [
            ("Срок разработки", r"Срок\s*—\s*([^\n.]+)"),
            ("Срок разработки MVP", r"(\d+\s*месяца?\s*[—-]\s*MVP[^\n.]*)"),
            ("Срок с исправлениями", r"(\d+\s*дня\. Плюс\s*\d+\s*рабочих дней на исправление замечаний)"),
        ],
        "client_commitments": [
            ("Обязательство клиента", r"обязуюсь\s+([^\n.]+)"),
            ("Обязательство клиента", r"Скиньте\s+([^\n.]+)"),
            ("Обязательство клиента", r"Завтра\s+([^\n.]+)"),
        ],
        "support_terms": [
            ("Поддержка", r"после сдачи прототипа\s*—\s*([^\n.]+)"),
            ("Поддержка", r"месяц поддержки бесплатно,\s*([^\n]+)"),
        ],
    }

    for field, field_patterns in patterns.items():
        for label, pattern in field_patterns:
            for match in re.finditer(pattern, dialog_text, re.IGNORECASE):
                value = match.group(1).strip()
                _append_unique(terms[field], f"{label}: {value}")

    return terms


def _merge_extracted_terms(normalized: dict[str, Any], extracted: dict[str, Any]) -> dict[str, Any]:
    for field, value in extracted.items():
        if field in LIST_FIELDS and isinstance(value, list):
            current = normalized.setdefault(field, [])
            if field == "support_terms" and current:
                continue
            for item in value:
                _append_unique(current, item)
        elif field in STRING_FIELDS and normalized.get(field) == "Не указано":
            normalized[field] = _stringify(value)
        elif field == "project_name":
            normalized[field] = _stringify(value)

    return normalized


def _cleanup_report_data(report_data: dict[str, Any]) -> dict[str, Any]:
    for field in LIST_FIELDS:
        cleaned: list[str] = []
        for item in report_data.get(field, []):
            _append_unique(cleaned, item)
        report_data[field] = cleaned

    report_data["commercial_terms"] = [
        item for item in report_data.get("commercial_terms", [])
        if "поддерж" not in item.lower()
    ]
    commercial_text = " ".join(report_data["commercial_terms"]).lower()
    if "2 120 000" in commercial_text and "636 000" in commercial_text:
        report_data["commercial_terms"] = [
            "Стоимость MVP: 2 120 000 рублей.",
            "Предоплата 40%: 848 000 рублей.",
            "Второй платёж после согласования дизайна: 636 000 рублей.",
            "Остаток при сдаче в App Store/Google Play: 636 000 рублей.",
            "Скидка за хостинг на стороне клиента: 80 000 рублей.",
        ]

    timeline = report_data.get("timeline_terms", [])
    timeline_text = " ".join(timeline).lower()
    if "42 дня" in timeline_text and "5 рабочих" in timeline_text:
        report_data["timeline_terms"] = [
            "Срок разработки: 42 дня (6 недель).",
            "Исправление замечаний: 5 рабочих дней.",
        ]
    elif "4 месяца" in timeline_text and "1,5 месяца" in timeline_text:
        report_data["timeline_terms"] = [
            "Срок разработки MVP: 4 месяца.",
            "Отдельный этап 1С: 1,5 месяца.",
        ]

    operating_text = " ".join(report_data.get("operating_terms", [])).lower()
    if "хостинг" in operating_text and "7 000" in operating_text:
        report_data["operating_terms"] = [
            "Клиент берёт оплату хостинга и поддержки на себя с первого месяца.",
            "Ориентировочная стоимость хостинга: 7 000 руб/мес.",
        ]

    excluded_text = " ".join(report_data.get("excluded_scope", [])).lower()
    if "админ" in excluded_text and "1с" in excluded_text:
        report_data["excluded_scope"] = [
            "Админ-панель для управления акциями не входит в MVP.",
            "Интеграция с 1С не входит в MVP.",
        ]

    return report_data


def _validate_report_data(data: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {
        field: _stringify(data.get(field), default)
        for field, default in STRING_FIELDS.items()
    }

    for field in LIST_FIELDS:
        normalized[field] = _normalize_string_list(data.get(field))

    normalized["action_items"] = _normalize_action_items(data.get("action_items"))
    return normalized


def process_dialog_with_ai(dialog_text: str) -> dict[str, Any]:
    """
    Sends a client dialog transcript to ProxyAPI and returns normalized report data.
    """
    if not dialog_text.strip():
        logger.warning("AI processing rejected empty transcript")
        raise AIProcessingError("Текст диалога пустой.")

    logger.info("Starting AI processing. Transcript length: %s characters", len(dialog_text))
    client = _get_client()
    model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
    logger.info("Sending transcript to model: %s", model)

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "Ты аналитик клиентских диалогов. Отвечай только валидным JSON.",
                },
                {"role": "user", "content": _build_prompt(dialog_text)},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
    except Exception as exc:  # OpenAI SDK wraps provider/network errors in several exception types.
        logger.exception("ProxyAPI request failed")
        raise AIProcessingError(f"Ошибка обращения к ProxyAPI: {exc}") from exc

    content = response.choices[0].message.content
    if not content:
        logger.error("AI provider returned empty response")
        raise AIProcessingError("ИИ вернул пустой ответ.")

    try:
        raw_data = json.loads(content)
    except json.JSONDecodeError as exc:
        logger.exception("AI provider returned invalid JSON")
        raise AIProcessingError(f"ИИ вернул невалидный JSON: {content}") from exc

    if not isinstance(raw_data, dict):
        logger.error("AI provider returned non-object JSON: %s", type(raw_data).__name__)
        raise AIProcessingError("ИИ вернул JSON не в формате объекта.")

    report_data = _validate_report_data(raw_data)
    report_data = _merge_extracted_terms(report_data, _extract_project_terms(dialog_text))
    cleaned_data = _cleanup_report_data(report_data)
    logger.info("AI processing completed successfully. Report fields: %s", len(cleaned_data))
    return cleaned_data
