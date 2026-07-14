
from __future__ import annotations

from langchain.tools import tool, InjectedToolArg  
from configs.logger import setup_logger
from langchain_chroma import Chroma
from typing import Annotated

logger = setup_logger("ticket_tool")

@tool
def ticket_tool(query: str, vs: Annotated[Chroma, InjectedToolArg]) -> str: # InjectedToolArg : Protects the db parameters from LLM
    """It finds the query in the vector store to get the relevant docs"""

    logger.debug("Calling ticketing tool")

    docs = vs.similarity_search(query, k=3)

    if not docs:
        return "NOT_FOUND"

    sections = []

    for index, doc in enumerate(docs, start=1):
        sections.append(
            f"Document {index}\n"
            f"Content: {doc.page_content}\n"
            f"Metadata: {doc.metadata}"
        )

    return "\n\n".join(sections)
