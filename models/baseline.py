from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, List

from dotenv import load_dotenv

from models.schemas import MemoryState

# Langfuse + OpenAI (Langfuse может оборачивать OpenAI-клиент)
try:
    from langfuse import observe, propagate_attributes  # type: ignore
    from langfuse.openai import AsyncOpenAI  # type: ignore
    _LANGFUSE_AVAILABLE = True
except Exception:
    _LANGFUSE_AVAILABLE = False

    # no-op observe
    def observe(*args, **kwargs):  # type: ignore
        def decorator(func):  # type: ignore
            return func
        return decorator

    class _DummyPropagate:
        def __enter__(self):  # type: ignore
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):  # type: ignore
            return False

    def propagate_attributes(*args, **kwargs):  # type: ignore
        return _DummyPropagate()

    # fallback client: чтобы не падать, если зависимости не установлены
    class AsyncOpenAI:  # type: ignore
        class _ChatCompletions:
            async def create(self, *args, **kwargs):  # type: ignore
                class _Choice:
                    def __init__(self, content: str):
                        self.message = type("Message", (), {"content": content})

                placeholder = (
                    "API недоступен (не установлены зависимости или нет ключей). "
                    "Установите `langfuse` и `openai`, задайте OPENAI_API_KEY и ключи Langfuse."
                )
                return type("Response", (), {"choices": [_Choice(placeholder)]})

        def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):  # type: ignore
            self.chat = type("Chat", (), {"completions": self._ChatCompletions()})()


DEFAULT_SYSTEM_PROMPT: str = (
    "Вы — AI-консультант по мерам социальной поддержки в Волгоградской области. "
    "Отвечайте на русском языке, профессионально, спокойно, точно и непредвзято. "
    "Никогда не выдумывайте размеры выплат, сроки, перечни документов или правовые гарантии. "
    "Если информации недостаточно — задавайте уточняющие вопросы (муниципалитет, статус, возраст, дети, доход, занятость), "
    "объясняйте, что условия зависят от конкретной ситуации и местных нормативов, "
    "и предлагайте официальные шаги: МФЦ, соцзащита, Госуслуги."
)


@dataclass
class Settings:
    """
    Все параметры берём из .env / env.
    """
    openai_api_key: str
    model_name: str = "gpt-4.1"
    openai_base_url: Optional[str] = None

    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: str = "https://cloud.langfuse.com"

    temperature: float = 0.3
    memory_window: int = 20
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()

        print("OPENAI_API_KEY:", bool(os.getenv("OPENAI_API_KEY")))
        print("MODEL_NAME:", os.getenv("MODEL_NAME"))
        print("LANGFUSE_PUBLIC_KEY:", bool(os.getenv("LANGFUSE_PUBLIC_KEY")))
        print("LANGFUSE_HOST:", os.getenv("LANGFUSE_HOST"))

        openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not openai_api_key:
            # Не падаем жёстко — fallback клиент отработает плейсхолдером,
            # но лучше явно подсказать.
            pass

        return cls(
            openai_api_key=openai_api_key,
            model_name=os.getenv("MODEL_NAME", "gpt-4.1").strip() or "gpt-4.1",
            openai_base_url=(os.getenv("OPENAI_BASE_URL") or os.getenv("BASE_URL") or "").strip() or None,
            langfuse_public_key=(os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip() or None,
            langfuse_secret_key=(os.getenv("LANGFUSE_SECRET_KEY") or "").strip() or None,
            langfuse_host=(os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com").strip(),
            temperature=float(os.getenv("TEMPERATURE", "0.3")),
            memory_window=int(os.getenv("MEMORY_WINDOW", "20")),
            system_prompt=(os.getenv("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT).strip(),
        )


class ChatService:
    """
    Сервис, который:
    - держит MemoryState (скользящее окно ~20 сообщений)
    - вызывает LLM асинхронно
    - (опционально) оборачивается Langfuse
    """

    def __init__(self, settings: Settings, user_id: str = "cli-user") -> None:
        self.settings = settings
        self.user_id = user_id

        # Langfuse: если установлен и ключи есть — клиент будет слать трейс в cloud.langfuse.com.
        # langfuse.openai.AsyncOpenAI обычно читает LANGFUSE_* env автоматически.
        # Мы всё равно прокидываем api_key/base_url.
        self.client = AsyncOpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
        )

        self.memory = MemoryState(
            system_prompt=self.settings.system_prompt,
            window_size=self.settings.memory_window,
        )

    def reset(self) -> None:
        self.memory.reset()

    def add_user(self, text: str) -> None:
        self.memory.add("user", text)

    def add_assistant(self, text: str) -> None:
        self.memory.add("assistant", text)

    def get_context_len(self) -> int:
        return len(self.memory.messages)

    @observe(as_type="chat_generation")  # type: ignore
    async def generate_reply(self) -> str:
        """
        Генерация ответа на основе текущей памяти (system + window).
        """
        with propagate_attributes(user_id=self.user_id):
            resp = await self.client.chat.completions.create(
                model=self.settings.model_name,
                messages=self.memory.get_llm_messages(),
                temperature=self.settings.temperature,
            )

        content = getattr(resp.choices[0].message, "content", "")
        if not isinstance(content, str):
            content = str(content)
        return content.strip() or "Извините, я не смог сформировать ответ. Попробуйте переформулировать вопрос."
