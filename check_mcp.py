from orchestrator import Orchestrator
o = Orchestrator()
for c in o.tools.search("Я потерял карту «#ВМЕСТОДЕНЕГ». Сколько стоит выдача новой карты?"):
    page = f" стр. {c.page}" if c.page else ""
    print(f"{c.score:.3f} {c.source}{page} [{c.category}]:\n{c.text}\n")
o.close()


# import time
# print("1. Начинаем...")
#
# import config
# print("2. Конфиг загружен")
#
# print("3. Подключаемся к ChromaDB...")
# collection = config.get_collection()
# print(f"4. База подключена. Документов: {collection.count()}")
#
# print("5. Загружаем модель и ищем...")
# start = time.time()
# results = collection.query(query_texts=["Я потерял карту «#ВМЕСТОДЕНЕГ». Сколько стоит выдача новой карты?"], n_results=2)
# print(f"6. Поиск завершен за {time.time() - start:.2f} секунд")
#
# for doc in results['documents'][0]:
#     print(f"   - {doc}...")
