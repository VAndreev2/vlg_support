from pydantic import BaseModel, Field
from typing import List, Optional


class RagMeasure(BaseModel):
    name: str = Field(..., description="Название меры (если есть в источниках)")
    why_relevant: str = Field(..., description="Почему релевантно запросу (1 строка)")
    conditions: str = Field(..., description="Условия (только из источников)")
    basis: str = Field(..., description="Основание (только из источников)")
    # Источники нужны бэкенду/отладке, но их не обязательно показывать пользователю
    sources: List[str] = Field(default_factory=list, description="Ссылки на источники вида S1, S2...")


class RagAnswer(BaseModel):
    tldr: str = Field(..., description="Короткое резюме (1-2 предложения)")
    matched_measures: List[RagMeasure] = Field(default_factory=list)
    missing_info_questions: List[str] = Field(default_factory=list)
    next_steps: List[str] = Field(default_factory=list)
