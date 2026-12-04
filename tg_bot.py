import os
from typing import List, Tuple

from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    ContextTypes,
    MessageHandler,
    CommandHandler,
    filters,
)

from dotenv import load_dotenv
from openai import OpenAI
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# импортируем вашу логику
from main import rag_answer, is_greeting

load_dotenv()

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

# === ИНИЦИАЛИЗАЦИЯ ОДИН РАЗ ===

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY,
)

vector_store = Chroma(
    collection_name="volgograd_support_measures",
    embedding_function=embeddings,
    persist_directory="RAG/chroma_db_support",
)

client = OpenAI(api_key=OPENAI_API_KEY)

# память на пользователя (in-memory, MVP)
user_histories: dict[int, List[Tuple[str, str]]] = {}


# === HANDLERS ===

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Здравствуйте! Я цифровой консультант по мерам поддержки "
        "в Волгоградской области.\n\n"
        "Задайте ваш вопрос."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text.strip()
    user_id = update.message.from_user.id

    history = user_histories.setdefault(user_id, [])

    if is_greeting(user_text):
        reply = "Привет! Чем могу помочь по мерам поддержки в Волгоградской области?"
        await update.message.reply_text(reply)
        history.append(("user", user_text))
        history.append(("assistant", reply))
        return

    result = rag_answer(
        user_request=user_text,
        vector_store=vector_store,
        client=client,
        history=history,
    )

    # Формируем человекочитаемый ответ
    parts = []

    if result.get("tldr"):
        parts.append(f"**Коротко:** {result['tldr']}")

    for i, m in enumerate(result.get("matched_measures", []), 1):
        parts.append(
            f"\n{i}) *{m['name']}*\n"
            f"Почему: {m['why_relevant']}\n"
            f"Условия: {m['conditions']}\n"
            f"Основание: {m['basis']}"
        )

    for q in result.get("missing_info_questions", []):
        parts.append(f"\n❓ {q}")

    for s in result.get("next_steps", []):
        parts.append(f"\n➡️ {s}")

    answer_text = "\n".join(parts) if parts else "Не удалось подобрать меры."

    await update.message.reply_text(
        answer_text,
        parse_mode="Markdown",
        disable_web_page_preview=True,
    )

    history.append(("user", user_text))
    history.append(("assistant", result.get("tldr", "")))


# === RUN ===

def main():
    app = ApplicationBuilder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Telegram bot started")
    app.run_polling()


if __name__ == "__main__":
    main()
