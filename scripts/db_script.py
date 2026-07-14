
import json
import sys
from langchain_core.documents import Document
from configs.logger import setup_logger
from configs.config import PERSIST_DIR, COLLECTION_NAME, embedding_model, openAI_key
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pathlib import Path

logger = setup_logger("create_DB")

def data_loader(data_dir: Path, _jsonFile: str):

    lc_embedding_model = OpenAIEmbeddings(api_key=openAI_key, model=embedding_model)

    try:
        
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=lc_embedding_model,
            persist_directory=PERSIST_DIR
        )

        logger.info("Loaded vector store")
        logger.info("Reading file %s", _jsonFile)

        with open(data_dir/_jsonFile, "r", encoding="utf-8") as read_json:
            data = json.load(read_json)
    except FileNotFoundError:
        logger.error("Json file %s not found", (data_dir/_jsonFile))
    except json.JSONDecodeError:
        logger.error("Json parsing error for %s", (data_dir/_jsonFile))
    except Exception as e:
        logger.error("Error caught : %s", e)
        sys.exit(1)

    documents = []

    logger.info("Creating Documents")
    for doc in data:
        ticket = f"""
            email_subject: {doc["subject"]}
            email_body: {doc["body"]}
            answer: {doc["answer"]}
            issue_type: {doc["type"]}
        """.strip()

        metadata = {
            "email_subject": doc["subject"],
            "email_body": doc["body"],
            "answer": doc["answer"],
            "type": doc["type"],
            "priority": doc["priority"]
        }

        document = Document(page_content=ticket, metadata=metadata)

        documents.append(document)

    vector_store = Chroma.from_documents(
        documents=documents,
        collection_name=COLLECTION_NAME,
        embedding=lc_embedding_model,
        persist_directory=PERSIST_DIR,
        collection_metadata={"hnsw:space": "cosine"} # use cosine to create index using multi-dimension vector graph as Data Structure
    )

    logger.info("Created vector Store")
    return vector_store

def create_db():
    data_dir = Path(__file__).parent.cwd()/"data"
    _jsonFile = "output.json"

    vector_store = data_loader(data_dir, _jsonFile)

    if isinstance(vector_store, Chroma):
        logger.debug("Data loaded in the vector store")
        logger.warning("Injection script completed, shutdown")
        sys.exit(0)
    else:
        logger.error("Initialization Failed: The object returned is not a valid Chroma VectorStore instance.")
        sys.exit(1)
