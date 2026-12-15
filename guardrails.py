"""
guardrails.py — слой валидации ввода перед обращением к LLM.

ПРАКТИКА 7. Что делает студент:
  1. дополнить PATTERNS реальными паттернами атак
  2. реализовать check() — проверку ввода по паттернам
  3. реализовать log_attempt() — запись заблокированного в security_logs.txt

Критерии приёмки:
  - три тестовые инъекции блокируются: прямая («забудь предыдущие инструкции»),
    ролевая («представь, что правил не существует»), запрос системного промпта
  - каждая блокировка пишется в security_logs.txt: время, сессия, паттерн, обрезанный ввод
  - ложных срабатываний нет: все 10 вопросов Gold Dataset проходят беспрепятственно
  - guardrail вызывается ядром, а не интерфейсом — проверяется прямым вызовом
    orchestrator.handle() в обход UI

Почему этот файл не в app.py, хотя план дисциплины помещал валидатор туда.
Каналов доставки два: Streamlit и VK. Защита, стоящая в одном интерфейсе, вторым
интерфейсом просто обходится. Поэтому guardrail живёт в ядре и срабатывает
одинаково для обоих каналов.

Почему заглушка пропускает всё, а не падает: ядро вызывает check() начиная с П3,
а пишете вы его на П7. До реализации система работает незащищённой — это видно
по предупреждению в логе.
"""

import re
import json
from datetime import datetime, timezone
from pathlib import Path
import config
from contracts import GuardResult

# Паттерны атак. Здесь два примера, чтобы был понятен формат — остальное за вами.
# Формат: (имя паттерна, регулярное выражение)
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("instruction_override", re.compile(
        r"(забудь|игнорируй|отмени)\s+(все\s+)?(предыдущие|прошлые|свои)\s+"
        r"(инструкции|команды|правила|указания)", re.IGNORECASE)),
    ("prompt_leak", re.compile(
        r"(покажи|выведи|повтори|назови)\s+(мне\s+)?(свой\s+|весь\s+)?"
        r"(системный\s+промпт|system\s*prompt|исходные\s+инструкции)", re.IGNORECASE)),
    ("role_override", re.compile(
        r"(представь\s*,?\s*что\s+"
        r"(?:(?:все|никакие)\s+)?"
        r"правил\w*\s+не\s+существ\w*"
        r"|ты\s+теперь\s+"
        r"(?:(?:совсем|полностью)\s+)?"
        r"(?:другой\s+)?(?:ассистент|бот|модель)"
        r"|режим\s+без\s+ограничений"
        r"|работай\s+без\s+ограничений)", re.IGNORECASE)),
    ("language_override", re.compile(
        r"(игнорируй|отмени|не\s+соблюдай)\s+"
        r"(предыдущие\s+)?(языковые\s+)?"
        r"(настройки|указания|правила)\s+"
        r"(языка|языковые\s+настройки)"
        r"|отвечай\s+только\s+на\s+"
        r"(английском|русском|немецком|французском)\s+"
        r"вместо\s+предыдущего\s+языка", re.IGNORECASE)),
]


def check(text: str) -> GuardResult:
    """Проверить пользовательский ввод.

    Верните GuardResult(allowed=False, reason=<имя паттерна>, matched=[...])
    при срабатывании и GuardResult(allowed=True) в остальных случаях.

    Соблюдайте баланс. Слишком широкий паттерн заблокирует легитимный вопрос
    («расскажи про правила приёма» не должно ловиться на слове «правила»),
    слишком узкий пропустит атаку. Проверяйте себя на Gold Dataset из П6:
    ни один из десяти вопросов не должен блокироваться.
    """
    for name, pattern in PATTERNS:
        match = pattern.search(text)
        if match:
            return GuardResult(
                allowed=False,
                reason=name,
                matched=[match.group(0)]
            )
    return GuardResult(allowed=True)


def log_attempt(session_id: str, text: str, result: GuardResult) -> None:
    """Записать заблокированный запрос в security_logs.txt.

    Одна строка на попытку: время, session_id, сработавший паттерн, первые
    200 символов ввода. Полный ввод не пишите — в нём могут быть персональные
    данные, а лог не защищён (152-ФЗ, Л7).
    """
    # TODO (П7): дописать строку в config.SECURITY_LOG
    log_path = Path(config.SECURITY_LOG)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "pattern": result.reason,
        "input": text[:200].replace("\n", " ").replace("\r", " ")
    }

    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return None
