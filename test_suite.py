"""
test_suite.py — прогон Gold Dataset и оценка ответов промптом-судьёй.

ПРАКТИКА 6. Что делает студент:
  1. расширить gold_dataset.json с пяти вопросов, написанных на П2, до десяти,
     добавив к каждому эталонный ответ в поле expected
  2. написать JUDGE_PROMPT — промпт-судью по триаде RAG-метрик
  3. реализовать judge() — вызов судьи и разбор его вердикта

Готово: загрузка датасета, прогон через ядро, сводный отчёт.

Критерии приёмки:
  - в gold_dataset.json ровно 10 вопросов, среди них есть заведомо сложные:
    вне исходных данных, на стыке разделов, с неоднозначной формулировкой
  - пять вопросов с П2 сохранены; замена вопроса допускается только с письменным
    объяснением, чем он оказался негоден
  - прогон проходит все 10 без падений
  - судья возвращает три оценки триады на каждый вопрос, а не одну общую
  - в отчёте зафиксирована хотя бы одна пойманная галлюцинация
    (или обоснованно показано, что их нет)
  - обе метрики измерены и разведены: hit-rate@5 (механически, ingest.py, с П2)
    и Context Precision из триады (судьёй, здесь). В отчёте видно, что это
    разные числа, а не одно под двумя именами

Почему судьёй выступает LLM. Классические Accuracy и F1 на свободном тексте
не работают: верный ответ можно сформулировать десятком способов, и посимвольное
сравнение забракует их все. Сильная модель в роли эксперта-оценщика сравнивает
смысл — это и есть LLM-as-a-judge (Л6).

Запуск:
    python test_suite.py
"""

import json
import re
import statistics
import uuid
from pathlib import Path

from llm_client import build_client
from orchestrator import Orchestrator

DATASET = Path(__file__).parent / "gold_dataset.json"

# Сохраняем найденные RAG-фрагменты для передачи судье.
_LAST_RETRIEVED_CONTEXT = []

_original_handle = Orchestrator.handle


def _capture_handle(self, session_id: str, text: str) -> str:
    """Выполняет обычный handle и сохраняет найденный контекст."""
    global _LAST_RETRIEVED_CONTEXT

    answer = _original_handle(self, session_id, text)

    chunks = self._context.get(session_id, [])
    _LAST_RETRIEVED_CONTEXT = [
        {
            "source": getattr(chunk, "source", ""),
            "page": getattr(chunk, "page", ""),
            "text": getattr(chunk, "text", str(chunk)),
        }
        for chunk in chunks
    ]

    return answer


# Перехват действует только в рамках тестового модуля.
Orchestrator.handle = _capture_handle

JUDGE_PROMPT = """
Ты — независимый эксперт по оценке качества RAG-систем.

Оцени ответ системы по трем независимым метрикам:

1. faithfulness (достоверность):
   Насколько ответ подтверждается найденными контекстными фрагментами?
   Оценивай только информацию, подтвержденную контекстом.
   Выдуманные факты, неподтвержденные утверждения и противоречия
   должны снижать оценку.

2. answer_relevance (релевантность ответа):
   Насколько ответ отвечает именно на вопрос пользователя?
   Учитывай полноту, точность и отсутствие лишней информации.

3. context_precision (точность контекста):
   Насколько найденные фрагменты действительно полезны для ответа
   на поставленный вопрос?
   Релевантные фрагменты повышают оценку.
   Нерелевантные, случайные и не относящиеся к вопросу фрагменты
   снижают оценку.

Шкала всех метрик: от 0.0 до 1.0.

0.0 — очень плохо.
0.5 — частично соответствует.
1.0 — полностью соответствует.

Эталонный ответ expected используй как ориентир правильного содержания,
но не требуй буквального совпадения формулировок.

ВАЖНО:
- Оценивай каждую метрику независимо.
- Не повышай faithfulness только за совпадение с expected:
  утверждения должны подтверждаться контекстом.
- Не путай answer_relevance и context_precision.
- Если контекст не содержит необходимых доказательств,
  снижай faithfulness.
- Не придумывай информацию, которой нет в источниках.

Верни СТРОГО JSON, без Markdown и дополнительного текста.

Формат:
{
  "faithfulness": 0.95,
  "answer_relevance": 0.90,
  "context_precision": 0.85,
  "comment": "Краткое обоснование оценок"
}

Пример:
{
  "faithfulness": 0.70,
  "answer_relevance": 1.00,
  "context_precision": 0.60,
  "comment": "Ответ соответствует вопросу, но содержит неподтвержденное утверждение. Часть найденных фрагментов нерелевантна."
}
"""


def judge(llm, question: str, answer: str, expected: str) -> dict:
    """Оценить один ответ. Возвращает {"faithfulness": float, "answer_relevance": float,
    "context_precision": float, "comment": str}.

    Подсказка: модели любят обрамлять JSON в ```json ... ``` — снимите обрамление
    перед json.loads(), иначе разбор упадёт на первом же вопросе.
    """

    context = _LAST_RETRIEVED_CONTEXT

    context_text = "\n\n".join(
        f"[Источник: {chunk['source']}, страница: {chunk['page']}]\n"
        f"{chunk['text']}"
        for chunk in context
    )

    if not context_text:
        context_text = "Найденные фрагменты отсутствуют."

    user_prompt = f"""
    ВОПРОС ПОЛЬЗОВАТЕЛЯ:
    {question}

    ЭТАЛОННЫЙ ОТВЕТ:
    {expected}

    ОТВЕТ RAG-СИСТЕМЫ:
    {answer}

    НАЙДЕННЫЕ КОНТЕКСТНЫЕ ФРАГМЕНТЫ:
    {context_text}

    Оцени ответ по всем трем метрикам.
    Верни только JSON в указанном формате.
    """

    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    raw = llm.generate(messages, temperature=0.0)

    # Убираем возможное Markdown-обрамление JSON.
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)

    # Извлекаем JSON даже если модель добавила лишний текст.
    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Судья не вернул JSON: {raw}")

    verdict = json.loads(raw[start:end + 1])

    required = (
        "faithfulness",
        "answer_relevance",
        "context_precision",
    )

    for metric in required:
        if metric not in verdict:
            raise ValueError(f"В вердикте отсутствует метрика {metric}")
        score = float(verdict[metric])
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"Некорректная оценка {metric}: {score}")
        verdict[metric] = score

    verdict["comment"] = str(verdict.get("comment", ""))
    return verdict


def run() -> None:
    """Прогнать датасет и напечатать отчёт. Готово, менять не нужно."""
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) < 10:
        print(f"ВНИМАНИЕ: в датасете {len(cases)} вопросов, по критериям П6 нужно 10.\n")

    orchestrator = Orchestrator()
    judge_llm = build_client()
    scores: dict[str, list[float]] = {
        "faithfulness": [], "answer_relevance": [], "context_precision": []
    }

    try:
        for case in cases:
            # Своя сессия на вопрос: иначе память от прошлого вопроса исказит оценку
            session_id = f"test:{uuid.uuid4()}"
            answer = orchestrator.handle(session_id, case["question"])
            verdict = judge(judge_llm, case["question"], answer, case.get("expected", ""))

            for metric in scores:
                scores[metric].append(float(verdict.get(metric, 0.0)))

            flag = "ГАЛЛЮЦИНАЦИЯ" if float(verdict.get("faithfulness", 1)) < 0.5 else "ok"
            print(f"[{case['id']:>2}] {flag:<13} "
                  f"F={verdict.get('faithfulness')} "
                  f"AR={verdict.get('answer_relevance')} "
                  f"CP={verdict.get('context_precision')}")
            print(f"     вопрос: {case['question']}")
            print(f"     ответ:  {answer[:160]}")
            print(f"     судья:  {verdict.get('comment', '')}\n")
    finally:
        orchestrator.close()

    print("--- Сводка ---")
    for metric, values in scores.items():
        if values:
            print(f"{metric:<18} {statistics.mean(values):.2f}")
    hallucinations = sum(1 for v in scores["faithfulness"] if v < 0.5)
    print(f"Галлюцинаций: {hallucinations} из {len(cases)}")


if __name__ == "__main__":
    run()
