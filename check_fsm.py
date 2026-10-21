import logging
logging.basicConfig(level=logging.INFO)
from orchestrator import Orchestrator

phrases = [
    # analyst
    "Что такое платежный период?",
    "Я потерял карту «#ВМЕСТОДЕНЕГ». Сколько стоит выдача новой карты?",
    "Хочу погасить кредит по карте досрочно. Что для этого нужно?",
    # clarifier
    "Я вернул товар. Что с кредитом?",
    "Если я не успел вовремя, мне теперь что будет?",
    "Что будет если я пропустил платеж?",
    # unk analyst
    "asdf qwerty",
]

o = Orchestrator()
try:
    for p in phrases:
        intent = o.detect_intent(p)
        role = o.route("test", intent)
        print(f"{p[:40]:<42} интент {intent:<12} роль {role}")
finally:
    o.close()
