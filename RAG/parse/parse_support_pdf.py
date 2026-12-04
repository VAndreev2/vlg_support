import json
import re
from pathlib import Path
import pdfplumber


# =========================
# НАСТРОЙКИ
# =========================

PDF_PATH = Path("information.pdf")

# output.json будет сохранён рядом с этим .py файлом
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = SCRIPT_DIR / "output.json"


# =========================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =========================

def normalize_cell(text: str) -> str:
    """Минимальная чистка без перефразирования."""
    if not text:
        return ""

    # Склейка разорванных слов: "госу-\nдарственной" → "государственной"
    text = re.sub(r"-\s*\n\s*", "", text)

    # Остальные переводы строк → пробел
    text = re.sub(r"\s*\n\s*", " ", text)

    # Нормализация пробелов
    text = re.sub(r"[ \t]+", " ", text).strip()

    return text


def is_row_number(cell: str) -> bool:
    if not cell:
        return False
    return bool(re.fullmatch(r"\d+", normalize_cell(cell)))


def extract_section_label(page_text: str) -> str:
    """
    Ищем заголовки вида:
    'I. ПОДДЕРЖКА ИНВЕСТИЦИОННОЙ ДЕЯТЕЛЬНОСТИ'
    """
    if not page_text:
        return ""

    text = re.sub(r"\s+", " ", page_text).strip()
    match = re.search(r"\b([IVX]+)\.\s*([А-ЯЁA-Z].{0,150})", text)

    if not match:
        return ""

    return f"{match.group(1)}. {match.group(2)}".strip()


# =========================
# ОСНОВНАЯ ЛОГИКА ПАРСИНГА
# =========================

def parse_pdf(pdf_path: Path) -> list[dict]:
    results = []

    current_category = ""
    current_section = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text() or ""

            # Обновляем текущий раздел
            section = extract_section_label(page_text)
            if section:
                current_section = section

            table = page.extract_table()
            if not table:
                continue

            for row in table:
                if not row or len(row) < 4:
                    continue

                c0, c1, c2, c3 = row[:4]

                # Строка-категория (без номера)
                if c0 and not is_row_number(c0) and not any([c1, c2, c3]):
                    current_category = normalize_cell(c0)
                    continue

                # Строка меры поддержки
                if is_row_number(c0):
                    results.append({
                        "name": normalize_cell(c1),
                        "conditions": normalize_cell(c2),
                        "basis": normalize_cell(c3),

                        # метаданные — крайне полезны для RAG
                        "row_no": int(normalize_cell(c0)),
                        "page": page_index,
                        "category": current_category,
                        "section": current_section,
                    })

    return results


# =========================
# ТОЧКА ВХОДА
# =========================

def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF файл не найден: {PDF_PATH}")

    data = parse_pdf(PDF_PATH)

    OUTPUT_PATH.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"✔ Извлечено записей: {len(data)}")
    print(f"✔ Файл сохранён: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
