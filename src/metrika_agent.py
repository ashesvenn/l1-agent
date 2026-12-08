"""
Шаблон для итогового проекта: агент с 4 tools.

Инструменты: search_docs, search_tickets, check_service_status, create_ticket.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from src.rag_pipeline import MetrikaRAG, RagConfig

load_dotenv()

DOCS_DIR = Path(os.getenv('METRIKA_DOCS_PATH', 'data/docs'))

# Учебные данные из практики 03
TICKETS: list[dict[str, Any]] = [
    {
        'id': 'TICK-1001',
        'title': 'Нет данных в отчётах после установки счётчика',
        'status': 'open',
        'component': 'collection',
        'summary': 'Клиент установил код вчера, отчёты пустые.',
    },
    {
        'id': 'TICK-1002',
        'title': 'Вебвизор не записывает визиты',
        'status': 'open',
        'component': 'webvisor',
        'summary': 'Несколько клиентов за час: вебвизор пустой.',
    },
    {
        'id': 'TICK-1003',
        'title': 'Цели не срабатывают на кнопку',
        'status': 'resolved',
        'component': 'goals',
        'summary': 'Решено: неверный селектор CSS. Проверка _ym_debug=2.',
    },
    {
        'id': 'TICK-1004',
        'title': 'Расхождение с Директом по конверсиям',
        'status': 'open',
        'component': 'reports',
        'summary': 'Разная атрибуция и окна конверсии.',
    },
    {
        'id': 'TICK-1005',
        'title': 'Экспорт отчёта падает по таймауту',
        'status': 'open',
        'component': 'export',
        'summary': 'Массовые жалобы на экспорт за последний час.',
    },
]

COMPONENTS: dict[str, dict[str, str]] = {
    'collection': {'status': 'operational', 'detail': 'Сбор хитов штатно.'},
    'webvisor': {'status': 'degraded', 'detail': 'Пустые записи Вебвизора в части регионов.'},
    'goals': {'status': 'operational', 'detail': 'Цели в норме.'},
    'reports': {'status': 'operational', 'detail': 'Отчёты штатно.'},
    'export': {'status': 'down', 'detail': 'Экспорт недоступен: инцидент.'},
    'api': {'status': 'operational', 'detail': 'API в пределах SLO.'},
}

_CREATED: list[dict[str, Any]] = []


def reset_runtime_state() -> None:
    _CREATED.clear()


@tool
def search_docs(query: str, top_k: int = 3) -> str:
    """
    Ищет в справке Метрики (snapshot).

    Когда вызывать: how-to по установке счётчика, коду, целям, Вебвизору.
    Когда НЕ вызывать: статус сервиса, поиск тикетов, создание тикета.
    """
    rag = MetrikaRAG.index_docs(DOCS_DIR, RagConfig(top_k=top_k))
    found = rag.retrieve(query, top_k=top_k)
    results = [
        {
            'path': hit['path'],
            'title': hit['title'],
            'excerpt': hit['text'],
        }
        for hit in found
    ]
    return json.dumps({'results': results}, ensure_ascii=False)


@tool
def search_tickets(query: str, status: Literal['open', 'resolved', 'any'] = 'open') -> str:
    """
    Ищет похожие учебные тикеты.

    Когда вызывать: понять массовость жалобы.
    Когда НЕ вызывать: чистый how-to из документации.
    """
    tokens = [t for t in query.lower().replace(',', ' ').split() if len(t) > 2]
    results = []
    for ticket in TICKETS + _CREATED:
        if status != 'any' and ticket.get('status') != status:
            continue
        hay = f"{ticket.get('title', '')} {ticket.get('summary', '')} {ticket.get('component', '')}".lower()
        score = sum(1 for t in tokens if t in hay)
        if score > 0:
            results.append({**ticket, 'match_score': score})
    results.sort(key=lambda x: x.get('match_score', 0), reverse=True)
    return json.dumps({'query': query, 'status': status, 'results': results[:5]}, ensure_ascii=False)


@tool
def check_service_status(component: str) -> str:
    """
    Учебный статус компонента: collection|webvisor|goals|reports|export|api.

    Когда вызывать: подозрение на массовый сбой.
    Когда НЕ вызывать: единичный how-to про установку кода.
    """
    key = component.strip().lower()
    if key not in COMPONENTS:
        return json.dumps({'error': 'unknown_component', 'allowed': sorted(COMPONENTS)}, ensure_ascii=False)
    return json.dumps({'component': key, **COMPONENTS[key]}, ensure_ascii=False)


@tool
def create_ticket(title: str, component: str, details: str) -> str:
    """
    Создаёт учебный тикет (только запись).

    Blast radius минимальный. Звать только если решения нет.
    """
    ticket = {
        'id': f'TICK-{uuid.uuid4().hex[:6].upper()}',
        'title': title.strip(),
        'status': 'open',
        'component': component.strip().lower(),
        'summary': details.strip(),
    }
    _CREATED.append(ticket)
    return json.dumps({'created': ticket}, ensure_ascii=False)


ALL_TOOLS = [search_docs, search_tickets, check_service_status, create_ticket]

SYSTEM_PROMPT = """Ты — агент L1-поддержки Яндекс Метрики.
Работай Thought → Action → Observation. Сначала инструмент, потом ответ клиенту.

How-to про установку/код/цели/Вебвизор — сначала search_docs по справке.
Массовый сбой, таймауты, «у всех», «уже час» — check_service_status и/или search_tickets.
Если status=down/degraded или много open-тикетов — не советуй сразу «почините у себя».
create_ticket — только если решения нет.

Корпус документации учебный. Отвечай кратко по-русски после Observation.
"""


def build_llm() -> ChatOpenAI:
    """Создает LLM client для агента."""
    api_key = os.getenv('LLM_API_KEY', '')
    base_url = os.getenv('LLM_BASE_URL', 'https://api.eliza.yandex.net/raw/openrouter/v1')
    model = os.getenv('LLM_MODEL', 'openai/gpt-oss-20b')

    if not api_key or 'ваш_' in api_key:
        raise RuntimeError('Задайте LLM_API_KEY')

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=0,
        max_tokens=1500,
    )


def build_agent(llm=None):
    """Создает ReAct агента с 4 tools."""
    return create_react_agent(model=llm or build_llm(), tools=ALL_TOOLS, prompt=SYSTEM_PROMPT)


def extract_trace(messages) -> list[dict]:
    """Извлекает trace из messages агента."""
    trace: list[dict] = []
    for msg in messages:
        tool_calls = getattr(msg, 'tool_calls', None)
        if tool_calls:
            for call in tool_calls:
                if isinstance(call, dict):
                    trace.append(
                        {
                            'event': 'action',
                            'tool': call.get('name'),
                            'args': call.get('args'),
                            'id': call.get('id'),
                        }
                    )
                else:
                    trace.append(
                        {
                            'event': 'action',
                            'tool': getattr(call, 'name', None),
                            'args': getattr(call, 'args', None),
                            'id': getattr(call, 'id', None),
                        }
                    )
        if msg.__class__.__name__ == 'ToolMessage':
            trace.append(
                {
                    'event': 'observation',
                    'tool': getattr(msg, 'name', None),
                    'content': str(getattr(msg, 'content', '')),
                }
            )
    return trace


def run_agent(question: str, agent=None) -> dict:
    """
    Запускает агента и возвращает ответ + trace.

    Returns:
        {'answer': str, 'trace': list[dict], 'messages': list}
    """
    graph = agent or build_agent()
    result = graph.invoke({'messages': [{'role': 'user', 'content': question}]})
    messages = result.get('messages') or []
    final_text = ''
    for msg in reversed(messages):
        content = getattr(msg, 'content', None)
        if content and not getattr(msg, 'tool_calls', None):
            final_text = content if isinstance(content, str) else str(content)
            break
    return {'answer': final_text, 'messages': messages, 'trace': extract_trace(messages)}


if __name__ == '__main__':
    import sys

    q = ' '.join(sys.argv[1:]) or 'Куда поставить код счётчика Яндекс Метрики?'
    out = run_agent(q)
    print(out['answer'])
    print('--- TRACE ---')
    print(json.dumps(out['trace'], ensure_ascii=False, indent=2))
