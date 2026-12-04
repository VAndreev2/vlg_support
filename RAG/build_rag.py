import os
import json
import hashlib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# === Настройки ===
JSON_PATH = Path("cleaned.json")          # очищенный JSON (category/section/name/conditions/basis)
PERSIST_DIR = Path("chroma_db_support")
COLLECTION_NAME = "volgograd_support_measures"

# Если True — удалит коллекцию и создаст заново (без дублей, чистая пересборка)
RESET_COLLECTION = False


def normalize(s: str) -> str:
    return " ".join((s or "").split()).strip()


def make_stable_id(rec: dict[str, Any]) -> str:
    """
    Стабильный id документа: хеш по ключевым полям.
    Важно: НЕ включаем условия слишком агрессивно? — включаем, чтобы различать похожие меры.
    """
    key = "|".join([
        normalize(rec.get("section", "")),
        normalize(rec.get("category", "")),
        normalize(rec.get("name", "")),
        normalize(rec.get("conditions", "")),
        normalize(rec.get("basis", "")),
    ])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def record_to_document(rec: dict[str, Any]) -> Document:
    category = normalize(rec.get("category", ""))
    section = normalize(rec.get("section", ""))
    name = normalize(rec.get("name", ""))
    conditions = normalize(rec.get("conditions", ""))
    basis = normalize(rec.get("basis", ""))

    # Векторизуем структурированную “карточку”
    content = (
        f"Раздел: {section}\n"
        f"Категория: {category}\n"
        f"Наименование: {name}\n"
        f"Условия: {conditions}\n"
        f"Основание: {basis}"
    ).strip()

    metadata = {
        "section": section,
        "category": category,
        "name": name,
    }

    return Document(page_content=content, metadata=metadata)


def main():
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY не найден в окружении/.env")

    if not JSON_PATH.exists():
        raise FileNotFoundError(f"JSON не найден: {JSON_PATH}")

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY,
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(PERSIST_DIR),
    )

    if RESET_COLLECTION:
        # Удаляем коллекцию целиком и создаем заново
        try:
            vector_store._collection.delete(where={})
        except Exception:
            # На разных версиях Chroma может отличаться API удаления.
            # Если упадёт — просто удалите папку PERSIST_DIR вручную.
            pass

    documents: list[Document] = []
    ids: list[str] = []

    seen = set()
    for rec in data:
        # минимальная валидация
        if not normalize(rec.get("name", "")):
            continue

        doc_id = make_stable_id(rec)
        if doc_id in seen:
            continue
        seen.add(doc_id)

        documents.append(record_to_document(rec))
        ids.append(doc_id)

    # add_documents с ids предотвращает размножение дублей при повторной сборке
    vector_store.add_documents(documents, ids=ids)

    print(f"✔ Документов подготовлено: {len(documents)}")
    print(f"✔ Persist dir: {PERSIST_DIR.resolve()}")
    print(f"✔ Collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()
