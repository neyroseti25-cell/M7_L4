import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from aiogram.enums import ParseMode

from config import BOT_TOKEN
from agent import process_query

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


@dp.message(CommandStart())
async def cmd_start(message: types.Message) -> None:
    await message.answer(
        "Добро пожаловать в Службу заботы ретрита «Познай себя» 🏔\n\n"
        "Я здесь, чтобы помочь тебе с организационными вопросами: "
        "трансфер, проживание, связь и многое другое.\n"
        "Просто напиши свой вопрос — и я постараюсь помочь."
    )


@dp.message()
async def handle_message(message: types.Message) -> None:
    if not message.text:
        return

    logger.info("Incoming message from user %s: %s", message.from_user.id, message.text[:80])

    try:
        response = await process_query(message.text)
        await message.answer(response)
    except Exception as e:
        logger.exception("Ошибка при обработке запроса: %s", e)
        await message.answer(
            "Прости, сейчас я не могу обработать твой запрос — "
            "возможно, сервис временно недоступен. Попробуй чуть позже "
            "или напиши организатору напрямую."
        )


async def main() -> None:
    logger.info("Бот «Познай себя» запускается…")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
