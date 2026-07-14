
from configs.logger import setup_logger
import sys
import os
from dotenv import load_dotenv

load_dotenv()

openAI_key: str = os.getenv("openAI_key", "")
chat_model: str = os.getenv("chat_model")
embedding_model: str = os.getenv("embedding_model")

PERSIST_DIR = "./rag_vectorestore"
COLLECTION_NAME = "support_tickets"
MAX_ATTEMPT = 3

logger = setup_logger("config")

if openAI_key=="sk-proj--" or openAI_key=="":
    logger.error("No openAI key found")
    sys.exit(1)


REDIS_HOST = os.getenv("REDIS_HOST")
REDIS_PORT = os.getenv("REDIS_PORT")


logger.info("OpenAI key found !!")
