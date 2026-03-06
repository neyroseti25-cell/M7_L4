import os
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN: str = os.getenv("BOT_TOKEN", "")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

if not BOT_TOKEN:
    raise ValueError("BOT_TOKEN не задан. Создай файл .env по образцу .env.example")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY не задан. Создай файл .env по образцу .env.example")
