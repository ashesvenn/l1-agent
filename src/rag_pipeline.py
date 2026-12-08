"""Шаблон для итогового проекта: RAG с классовой архитектурой."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI
from rank_bm25 import BM25Okapi

# Цена в курсе: 0,1 ₽ за 1000 токенов (вход + выход).
PRICE_PER_1K_RUB = 0.1

# Путь до выгрузки документации Яндекс Метрики
DEFAULT_DOCS_DIR = Path(os.getenv('METRIKA_DOCS_PATH', 'data/docs'))

# Служебные слова для очистки запроса перед BM25.
QUERY_STOPWORDS = frozenset(
    {
        'и', 'в', 'на', 'по', 'для', 'а', 'с', 'к', 'из', 'не',
        'у', 'или', 'это', 'что', 'как', 'где', 'такое',
    }
)

# Тестовые вопросы для smoke test
GOLDEN_QA = [
    {
        'id': 'q1',
        'question': 'Куда поставить код счётчика Яндекс Метрики?',
        'relevant_paths': [
            'ru/troubleshooting/install-tag.md',
            'ru/general/creating-counter.md',
            'ru/quick-start.md',
            'ru/code/install',
        ],
    },
    {
        'id': 'q2',
        'question': 'Как проверить, что счётчик установлен корректно?',
        'relevant_paths': [
            'ru/general/check-counter.md',
            'ru/troubleshooting/install-tag.md',
            'ru/quick-start.md',
        ],
    },
    {
        'id': 'q3',
        'question': 'Что такое Вебвизор?',
        'relevant_paths': ['ru/webvisor', 'ru/general/counter-webvisor.md'],
    },
    {
        'id': 'q4',
        'question': 'Как создать цель в Метрике?',
        'relevant_paths': [
            'ru/general/goal',
            'ru/general/choose-goal.md',
            'ru/simple-goal',
            'ru/integrated-goal',
            'ru/general/goals.md',
        ],
    },
    {
        'id': 'q5',
        'question': 'Почему в отчётах нет данных после установки счётчика?',
        'relevant_paths': [
            'ru/troubleshooting',
            'ru/general/check-counter.md',
            'ru/general/sources-qanda.md',
        ],
    },
]


def precision_at_k(retrieved_paths: list[str], relevant_paths: set[str], k: int) -> float:
    """
    Precision@k для оценки качества retrieval.

    Найденный путь засчитывается, если он:
    - точно совпадает с relevant_path, ИЛИ
    - является его префиксом (ru/webvisor → ru/webvisor/info.md)

    Args:
        retrieved_paths: Список путей из sources (например, ['ru/webvisor/info.md', 'ru/quick-start.md'])
        relevant_paths: Множество релевантных путей (например, {'ru/webvisor', 'ru/general/counter-webvisor.md'})
        k: Количество top результатов для оценки

    Returns:
        float в [0, 1] — доля релевантных среди top-k
    """
    top_k = retrieved_paths[:k]
    if not top_k:
        return 0.0

    def is_hit(path: str) -> bool:
        """Проверяет, что path релевантен (точное совпадение или префикс)."""
        return any(
            path == r or path.startswith(r.rstrip('/') + '/')
            for r in relevant_paths
        )

    hits = sum(1 for p in top_k if is_hit(p))
    return hits / min(k, len(top_k))


# --- Indexing ---

def extract_title(text: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('# '):
            return line[2:].strip()
    return ''


def split_into_chunks(text: str, max_chars: int = 4000) -> list[str]:
    paragraphs = text.split('\n\n')

    chunks = []
    current = ''

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        if len(paragraph) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ''

            for start in range(0, len(paragraph), max_chars):
                chunks.append(
                    paragraph[start:start + max_chars].strip()
                )

            continue

        candidate = (
            paragraph
            if not current
            else current + '\n\n' + paragraph
        )

        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current.strip())
            current = paragraph

    if current:
        chunks.append(current.strip())

    return chunks


# --- Retrieval ---

def tokenize(text: str) -> list[str]:
    text = text.lower().replace('ё', 'е')
    return re.findall(r'[A-Za-zА-Яа-я0-9_]+', text)


def prepare_query(question: str) -> list[str]:
    tokens = tokenize(question)

    cleaned_tokens = [
        token
        for token in tokens
        if token not in QUERY_STOPWORDS
    ]

    return cleaned_tokens or tokens


# --- Augmentation ---

def build_prompt(question: str, chunks: list[dict]) -> str:
    context_parts = []

    for index, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f'[{index}]\n'
            f'path={chunk["path"]}\n'
            f'{chunk["text"]}'
        )

    context = '\n\n'.join(context_parts)

    return (
        f'CONTEXT\n\n'
        f'{context}\n\n'
        f'QUESTION\n'
        f'{question}'
    )


# --- Generation ---

def calculate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    total_tokens = prompt_tokens + completion_tokens
    return round(
        total_tokens / 1000 * PRICE_PER_1K_RUB,
        4,
    )


@dataclass
class RagConfig:
    """Конфигурация RAG pipeline."""
    chunk_size: int = 4000
    top_k: int = 3


class MetrikaRAG:
    """RAG для справки Яндекс Метрики (BM25 + metadata boost)."""

    def __init__(self, docs_dir: Path = DEFAULT_DOCS_DIR, config: RagConfig | None = None):
        """
        Args:
            docs_dir: Путь до документации (metrica-docs-snapshot/docs)
            config: Конфигурация (chunk_size, top_k)
        """
        self.docs_dir = Path(docs_dir)
        if not self.docs_dir.is_absolute():
            self.docs_dir = Path(__file__).resolve().parent.parent / self.docs_dir
        self.config = config or RagConfig()
        self.chunks = []
        self.bm25 = None

    @classmethod
    def index_docs(cls, docs_dir: Path, config: RagConfig | None = None) -> 'MetrikaRAG':
        """
        Офлайн-индексация документации.

        1. Рекурсивно читает все *.md файлы из docs_dir
        2. Разбивает на чанки (по абзацам, max chunk_size символов)
        3. Строит BM25 индекс

        Args:
            docs_dir: Путь до документации
            config: Конфигурация

        Returns:
            Проиндексированный MetrikaRAG
        """
        rag = cls(docs_dir, config)

        if (rag.docs_dir / 'docs' / 'ru').is_dir():
            rag.docs_dir = rag.docs_dir / 'docs'

        for file_path in rag.docs_dir.rglob('*.md'):
            text = file_path.read_text(encoding='utf-8')
            relative_path = file_path.relative_to(rag.docs_dir).as_posix()
            title = extract_title(text)

            for chunk_text in split_into_chunks(text, rag.config.chunk_size):
                rag.chunks.append({
                    'path': relative_path,
                    'title': title,
                    'text': chunk_text,
                })

        if not rag.chunks:
            raise FileNotFoundError(f'Нет документов в {rag.docs_dir}')

        tokenized_chunks = [
            tokenize(chunk['title'] + ' ' + chunk['text'])
            for chunk in rag.chunks
        ]
        rag.bm25 = BM25Okapi(tokenized_chunks)
        return rag

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Поиск top-k релевантных чанков.

        1. BM25 ранжирование по тексту чанка
        2. Бонус за совпадение токенов query с path и title
        3. Дедупликация по path (берем лучший чанк на документ)

        Args:
            query: Вопрос пользователя
            top_k: Количество результатов (default: self.config.top_k)

        Returns:
            list[dict] с полями: path, title, text, score
        """
        if self.bm25 is None:
            raise RuntimeError('Сначала вызовите index_docs()')

        top_k = top_k if top_k is not None else self.config.top_k
        query_tokens = prepare_query(query)
        scores = self.bm25.get_scores(query_tokens)
        scored_chunks = []

        for chunk, score in zip(self.chunks, scores):
            metadata_tokens = set(
                tokenize(chunk['path'] + ' ' + chunk['title'])
            )
            overlap = len(set(query_tokens) & metadata_tokens)
            final_score = float(score) + 2.0 * overlap
            scored_chunks.append((final_score, chunk))

        scored_chunks.sort(key=lambda item: item[0], reverse=True)

        results = []
        seen_paths = set()

        for score, chunk in scored_chunks:
            if chunk['path'] in seen_paths:
                continue

            results.append({**chunk, 'score': score})
            seen_paths.add(chunk['path'])

            if len(results) >= top_k:
                break

        return results

    def generate(self, query: str, top_k: int | None = None) -> dict:
        """
        Полный RAG: Retrieval + Augmentation + Generation.

        1. retrieve(query, top_k) → chunks
        2. Собрать промпт: system + CONTEXT (chunks) + QUESTION
        3. Вызвать LLM (OpenAI-совместимый клиент)
        4. Вернуть answer, sources (пути), cost_rub

        Args:
            query: Вопрос пользователя
            top_k: Количество источников

        Returns:
            {
                'answer': str,           # Ответ модели
                'sources': list[str],    # Пути файлов (top-k)
                'cost_rub': float        # Стоимость запроса
            }
        """
        retrieved_chunks = self.retrieve(query, top_k)
        prompt = build_prompt(query, retrieved_chunks)

        api_key = os.getenv('LLM_API_KEY', '')
        base_url = os.getenv(
            'LLM_BASE_URL',
            'https://api.eliza.yandex.net/raw/openrouter/v1',
        )
        model = os.getenv('LLM_MODEL', 'openai/gpt-oss-20b')

        messages = [
            {
                'role': 'system',
                'content': (
                    'Ты отвечаешь на вопросы по документации Яндекс Метрики. '
                    'Отвечай только на основе переданного CONTEXT. '
                    'Если в CONTEXT недостаточно информации, честно скажи об этом. '
                    'В конце ответа обязательно укажи пути использованных документов '
                    'из CONTEXT в формате "Источники: path1, path2". '
                    'Указывай только те документы, на которые действительно опирался в ответе.'
                ),
            },
            {
                'role': 'user',
                'content': prompt,
            },
        ]

        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=1500,
        )

        answer = response.choices[0].message.content or ''
        usage = response.usage
        if usage is not None:
            prompt_tokens = usage.prompt_tokens
            completion_tokens = usage.completion_tokens
        else:
            from src.context_pipeline import count_tokens
            prompt_tokens = sum(count_tokens(message['content']) for message in messages)
            completion_tokens = count_tokens(answer)

        cost_rub = calculate_cost(prompt_tokens, completion_tokens)

        sources = [chunk['path'] for chunk in retrieved_chunks]
        return {
            'answer': answer,
            'sources': sources,
            'cost_rub': cost_rub,
        }
