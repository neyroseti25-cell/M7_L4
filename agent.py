import json
import logging
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import OPENAI_API_KEY

logger = logging.getLogger(__name__)

RESPONSES_PATH = Path(__file__).parent / "data" / "responses.json"

with open(RESPONSES_PATH, "r", encoding="utf-8") as f:
    RESPONSES: dict[str, str] = json.load(f)

LOGISTICS_KEYWORDS: dict[str, list[str]] = {
    "transfer": ["трансфер", "встреча", "дорога", "такси"],
    "tickets": ["билеты", "билет", "перелёт", "перелет", "рейс"],
    "internet": ["интернет", "wi-fi", "wifi", "связь", "сигнал"],
    "accommodation": [
        "проживание", "заселение", "комната", "размещение", "чемодан",
    ],
}

SPIRITUAL_KEYWORDS: list[str] = [
    "программа", "практики", "практика", "медитация", "арт-терапия",
    "психолог", "расписание", "инсайт", "экзистенциальный", "запрос",
]

SPIRITUAL_RESPONSE = "Пожалуйста, обсудите этот личный запрос с нашим проводником."

CLASSIFICATION_TEMPLATE = PromptTemplate(
    input_variables=["user_text"],
    template=(
        "Ты — ассистент «Службы заботы» выездного женского ретрита «Познай себя» "
        "в горах Кавказа. Целевая аудитория — женщины 30-40 лет, которые приезжают "
        "за безопасным погружением в себя, тишиной и контактом с природой.\n\n"
        "Проанализируй сообщение участницы и определи его категорию.\n"
        "Категории:\n"
        "- logistics  (вопросы про трансфер, билеты, интернет, проживание, дорогу, "
        "заселение, связь, такси, чемоданы)\n"
        "- spiritual  (вопросы про программу, практики, медитацию, арт-терапию, "
        "психолога, расписание, инсайты, экзистенциальные запросы)\n"
        "- other      (всё остальное)\n\n"
        "Если категория logistics — дополнительно определи подкатегорию: "
        "transfer, tickets, internet или accommodation.\n\n"
        "Ответь СТРОГО в формате:\n"
        "category: <logistics|spiritual|other>\n"
        "subcategory: <transfer|tickets|internet|accommodation|none>\n\n"
        "Сообщение участницы:\n{user_text}"
    ),
)

FREEFORM_TEMPLATE = PromptTemplate(
    input_variables=["user_text"],
    template=(
        "Ты — голос бренда «Познай себя», выездной женский ретрит в горах Кавказа. "
        "Ретрит — это безопасное пространство для погружения в себя, тишину и природу. "
        "Целевая аудитория — женщины 30-40 лет.\n\n"
        "Твой тон: тёплый, глубокий, обволакивающий поддержкой, как мудрая старшая "
        "сестра. Обращайся к женщине на «ты», без суеты и оценок. Не используй "
        "восклицательные знаки чрезмерно. Говори мягко, с заботой.\n\n"
        "Участница написала:\n«{user_text}»\n\n"
        "Ответь ей бережно и по существу. Если ты не знаешь точного ответа — "
        "мягко предложи уточнить или связаться с организатором."
    ),
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.3,
    api_key=OPENAI_API_KEY,
)

parser = StrOutputParser()

classify_chain = CLASSIFICATION_TEMPLATE | llm | parser
freeform_chain = FREEFORM_TEMPLATE | llm | parser


def _keyword_match_logistics(text: str) -> str | None:
    """Проверка по ключевым словам для логистики. Возвращает ключ или None."""
    lower = text.lower()
    for key, words in LOGISTICS_KEYWORDS.items():
        if any(w in lower for w in words):
            return key
    return None


def _keyword_match_spiritual(text: str) -> bool:
    lower = text.lower()
    return any(w in lower for w in SPIRITUAL_KEYWORDS)


def _parse_classification(raw: str) -> tuple[str, str]:
    """Извлекает category и subcategory из ответа LLM."""
    category = "other"
    subcategory = "none"
    for line in raw.strip().splitlines():
        line_lower = line.strip().lower()
        if line_lower.startswith("category:"):
            category = line_lower.split(":", 1)[1].strip()
        elif line_lower.startswith("subcategory:"):
            subcategory = line_lower.split(":", 1)[1].strip()
    return category, subcategory


async def process_query(user_text: str) -> str:
    """Главная точка входа: принимает текст пользователя, возвращает ответ."""

    logistics_key = _keyword_match_logistics(user_text)
    if logistics_key:
        logger.info("Keyword match → logistics/%s", logistics_key)
        return RESPONSES.get(logistics_key, RESPONSES.get("transfer", ""))

    if _keyword_match_spiritual(user_text):
        logger.info("Keyword match → spiritual")
        return SPIRITUAL_RESPONSE

    logger.info("No keyword match — calling LLM classifier")
    raw_text = await classify_chain.ainvoke({"user_text": user_text})
    category, subcategory = _parse_classification(raw_text)
    logger.info("LLM classification: category=%s, subcategory=%s", category, subcategory)

    if category == "logistics" and subcategory in RESPONSES:
        return RESPONSES[subcategory]

    if category == "spiritual":
        return SPIRITUAL_RESPONSE

    logger.info("Category 'other' — generating freeform response")
    return await freeform_chain.ainvoke({"user_text": user_text})
