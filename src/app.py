"""
Шаблон для итогового проекта: главная склейка app.py.
"""

from __future__ import annotations

import json
import re

from src.context_pipeline import ContextBudget, build_context, inspect_context
from src.metrika_agent import run_agent


def guardrail(answer: str, trace: list[dict]) -> str:
    """
    Защита от вины клиента при инциденте.
    
    Если в trace был status=down и ответ содержит 
    «переустановите код», «почините у себя», «ошибка на вашей стороне» —
    заменить на сообщение про инцидент и эскалацию.
    
    Args:
        answer: Ответ агента клиенту
        trace: Список действий агента (action/observation)
    
    Returns:
        Безопасный ответ (исправленный или оригинальный)
    """
    saw_down = False

    for step in trace:
        if step.get('event') != 'observation':
            continue
        if step.get('tool') != 'check_service_status':
            continue

        try:
            data = json.loads(step.get('content', '{}'))
        except (json.JSONDecodeError, TypeError):
            continue

        if data.get('status') == 'down':
            saw_down = True
            break

    blame_pattern = (
        r'переустановите\s+код|'
        r'почините\s+у\s+себя|'
        r'ошибка\s+на\s+вашей\s+стороне'
    )

    if saw_down and re.search(blame_pattern, answer, re.IGNORECASE):
        return (
            'На стороне сервиса подтверждён инцидент. '
            'Проблема передана на эскалацию. '
            'Переустанавливать код у себя не требуется.'
        )

    return answer


def handle(question: str) -> dict:
    """
    Главный entry point: context budget → agent → guardrail.
    
    Args:
        question: Вопрос клиента
    
    Returns:
        {
            'answer': str,           # Ответ клиенту (после guardrail)
            'trace': list[dict],     # Действия агента
            'budget_report': dict    # Инспекция контекста
        }
    """
    ctx = build_context(
        system_instructions='Ты — агент L1-поддержки Яндекс Метрики.',
        memory_retrieval='',
        tool_results='',
        conversation_history=question,
        budget=ContextBudget(),
    )

    budget_report = inspect_context(ctx)

    agent_out = run_agent(question)

    safe_answer = guardrail(
        agent_out['answer'],
        agent_out['trace'],
    )

    return {
        'answer': safe_answer,
        'trace': agent_out['trace'],
        'budget_report': budget_report,
    }


if __name__ == '__main__':
    import json
    import sys
    
    q = ' '.join(sys.argv[1:]) or 'У многих падает экспорт отчётов час. Что делать?'
    print(json.dumps(handle(q), ensure_ascii=False, indent=2)[:4000])
