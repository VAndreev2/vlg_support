import os
import json
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# OpenAI client for Structured Outputs (JSON Schema)
from openai import OpenAI

from models.prompt_templates import RAG_ZERO_SHOT
from models.schemas import RagAnswer  # Pydantic schema for structured output

load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

PERSIST_DIR = "RAG/chroma_db_support"
COLLECTION_NAME = "volgograd_support_measures"

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4.1"

# Retrieval tuning
K = 6
FETCH_K = 30
LAMBDA_MULT = 0.6
MAX_SOURCES_IN_PROMPT = 8

# Chat tuning
MAX_TURNS_MEMORY = 6  # сколько последних реплик (пары user/assistant) хранить в prompt


def is_greeting(text: str) -> bool:
    t = text.strip().lower()
    greetings = {
        "привет", "здравствуйте", "добрый день", "доброе утро", "добрый вечер",
        "хай", "hello", "hi", "прив", "ку", "дратути"
    }
    if t in greetings:
        return True
    if len(t) <= 12 and any(t.startswith(g) for g in greetings):
        return True
    return False


def format_sources(docs: List[Any]) -> str:
    """
    Формируем источники [S1..Sn] + метаданные (если есть).
    Эти источники используются ТОЛЬКО внутри промпта (для grounding).
    """
    blocks = []
    for i, doc in enumerate(docs, start=1):
        md = doc.metadata or {}
        header = {
            "category": md.get("category"),
            "section": md.get("section"),
            "name": md.get("name"),
            "basis": md.get("basis"),
            "page": md.get("page"),
            "row_no": md.get("row_no"),
        }
        header_clean = {k: v for k, v in header.items() if v not in (None, "", [])}
        blocks.append(
            f"[S{i} | meta={json.dumps(header_clean, ensure_ascii=False)}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(blocks)


def build_chat_context(history: List[Tuple[str, str]]) -> str:
    """
    history: список (role, text), где role = "user" | "assistant"
    """
    if not history:
        return "(контекста нет)"
    trimmed = history[-(MAX_TURNS_MEMORY * 2):]
    lines = []
    for role, text in trimmed:
        prefix = "Пользователь" if role == "user" else "Ассистент"
        lines.append(f"{prefix}: {text}")
    return "\n".join(lines)


def pretty_print(result: Dict[str, Any]) -> None:
    """
    Печать для пользователя.
    ВАЖНО: источники (S1/S2/...) намеренно НЕ показываем пользователю.
    """
    tldr = (result.get("tldr") or "").strip()
    if tldr:
        print("\nКоротко:", tldr, "\n")

    measures = result.get("matched_measures") or []
    if measures:
        print("Подходящие меры:")
        for idx, m in enumerate(measures, start=1):
            print(f"\n{idx}) {m.get('name','(без названия в источнике)')}")
            print("   Почему:", (m.get("why_relevant") or "").strip())
            print("   Условия:", (m.get("conditions") or "").strip())
            print("   Основание:", (m.get("basis") or "").strip())
    else:
        print("По источникам не удалось уверенно подобрать меры под запрос.")

    questions = result.get("missing_info_questions") or []
    if questions:
        print("\nЧто уточнить:")
        for q in questions:
            print(" -", q)

    steps = result.get("next_steps") or []
    if steps:
        print("\nСледующие шаги:")
        for s in steps:
            print(" -", s)
def enforce_no_additional_properties(node):
    """
    Рекурсивно:
    - ставит additionalProperties=false всем object-схемам
    - ставит required = list(properties.keys()) всем object-схемам
    Это нужно для strict json_schema response_format.
    """
    if isinstance(node, dict):
        if node.get("type") == "object":
            node["additionalProperties"] = False

            props = node.get("properties")
            if isinstance(props, dict):
                # ВАЖНО: перезаписываем required, а не setdefault
                node["required"] = list(props.keys())

        for k, v in list(node.items()):
            node[k] = enforce_no_additional_properties(v)

        return node

    if isinstance(node, list):
        return [enforce_no_additional_properties(x) for x in node]

    return node



def generate_structured_rag_answer(
    client: OpenAI,
    user_request: str,
    sources_text: str,
    chat_context: str,
) -> Dict[str, Any]:
    """
    Structured Output: модель обязана вернуть JSON по JSON Schema RagAnswer.
    """
    prompt_text = RAG_ZERO_SHOT.format(
        chat_context=chat_context,
        user_request=user_request,
        sources=sources_text,
    )

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "user", "content": prompt_text},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "RagAnswer",
                "schema": enforce_no_additional_properties(RagAnswer.model_json_schema()),
                "strict": True,
            },
        },
    )

    content = resp.choices[0].message.content or "{}"
    parsed = RagAnswer.model_validate_json(content)
    return parsed.model_dump()


def rag_answer(
    user_request: str,
    vector_store: Chroma,
    client: OpenAI,
    history: List[Tuple[str, str]],
) -> Dict[str, Any]:
    # MMR retrieval
    docs = vector_store.max_marginal_relevance_search(
        user_request,
        k=K,
        fetch_k=FETCH_K,
        lambda_mult=LAMBDA_MULT,
    )

    if not docs:
        # Возвращаем валидный объект схемы, чтобы UI/бэкенд не падал
        return RagAnswer(
            tldr="В базе не нашлось релевантных фрагментов для ответа на запрос.",
            matched_measures=[],
            missing_info_questions=[
                "Кто вы: физлицо, ИП или организация?",
                "Какая категория поддержки интересует (финансовая, налоговая, консультационная, иное)?",
                "Какая сфера деятельности/ситуация (инвестиции, МСП, соцподдержка, занятость и т.д.)?",
            ],
            next_steps=[
                "Уточните статус и категорию поддержки — я подберу меры по базе.",
            ],
        ).model_dump()

    sources_text = format_sources(docs[:MAX_SOURCES_IN_PROMPT])
    chat_context = build_chat_context(history)

    data = generate_structured_rag_answer(
        client=client,
        user_request=user_request,
        sources_text=sources_text,
        chat_context=chat_context,
    )

    # Если вы хотите хранить sources в бэкенде, оставляйте как есть.
    # Для вывода пользователю sources не печатаются (см. pretty_print()).
    return data


def main() -> None:
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )

    client = OpenAI(api_key=OPENAI_API_KEY)

    history: List[Tuple[str, str]] = []

    print("Чат-консультант (Волгоградская область). Команды: /help, /exit\n")

    while True:
        user_text = input("Вы: ").strip()
        if not user_text:
            continue

        cmd = user_text.lower()
        if cmd in {"/exit", "exit", "выход", "quit"}:
            print("Ассистент: До свидания!")
            break
        if cmd == "/help":
            print("Ассистент: Напишите вопрос про меру поддержки. Для выхода: /exit")
            continue

        if is_greeting(user_text):
            assistant_text = "Привет! Чем могу помочь по мерам поддержки в Волгоградской области?"
            print(f"\nАссистент: {assistant_text}\n")
            history.append(("user", user_text))
            history.append(("assistant", assistant_text))
            continue

        result = rag_answer(user_text, vector_store, client, history)

        # Печать пользователю (без S1/S2/...)
        print("\nАссистент:")
        pretty_print(result)
        print()

        # В историю кладём компактно (TL;DR), чтобы не раздувать контекст
        history.append(("user", user_text))
        history.append(("assistant", (result.get("tldr") or "").strip()))


if __name__ == "__main__":
    main()
