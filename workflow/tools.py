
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

    retriever = vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k":3}
    )

    response = retriever.invoke(query)

    if not response:
        return "No supported or similar docs found in the database."

    logger.debug(f"Retrieved docs: {len(response)}")

    for i, doc in enumerate(response):
            results += f"Doc {i}: \n{doc.page_content}\n\n"

    return response
