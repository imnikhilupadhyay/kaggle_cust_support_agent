
from typing import Literal
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from configs.logger import setup_logger
from workflow.state_graph import AgentState
from workflow.prompts import general_prompt_template, synthesizer_prompt_template, ticket_prompt_template
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from workflow.utility import get_runtime
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import END
from workflow.tools import ticket_tool
from langchain_core.output_parsers import StrOutputParser

logger = setup_logger("agents")

def custom_tools_call(state: AgentState, config: RunnableConfig) -> Command[Literal["ticket_search_agent"]]:

    last_message = state["messages"][-1]
    tool_messages = []
    _, _, vector_store = get_runtime(config)

    if getattr(last_message, "tool_calls", None):

        for tool_call in last_message.tool_calls:
            if tool_call["name"] != "ticket_tool":
                continue
            elif tool_call["name"] == "ticket_tool":
                
                logger.debug(f"Directly invoking ticket_tool with app vector store instance")
                
                retrieved_result = ticket_tool.invoke({
                    "query": tool_call["args"]["query"],
                    "vs": vector_store
                })

                tool_messages.append(
                    ToolMessage(
                        content=str(retrieved_result),
                        tool_call_id=tool_call["id"],
                        name=tool_call["name"],
                    )
                )
        
        return Command(
            update={
                "messages": tool_messages
            },
            goto="ticket_search_agent"
        )

def general_agent(state: AgentState, config: RunnableConfig) -> Command[Literal["__end__"]]:
    """The General Agent, asnwers follow-up questions"""

    query = state["query"]
    messages = state["messages"]

    PROMPT = ChatPromptTemplate.from_messages(
        [
            ("system", general_prompt_template),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    if not messages:
        messages = []

    logger.info("General Agent")

    llm, _, _ = get_runtime(config)

    response = (PROMPT | llm | StrOutputParser()).invoke({
        "query": query,
        "messages": messages
    })

    return Command(
        update={
            "final_answer": response,
            "messages": [HumanMessage(query), AIMessage(response)]
        },
        goto=END
    )



def ticket_search_agent(state: AgentState, config: RunnableConfig) -> Command[Literal["tools", "synthesizer"]]:
    """Agent, which checks for the information in the retrieved doc to generate the answer"""

    query = state["query"]
    messages = state.get("messages", [])

    PROMPT = ChatPromptTemplate.from_messages(
        [
            ("system", ticket_prompt_template),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    logger.info("Ticket Agent")

    llm, _, _ = get_runtime(config)

    # Very important to fix the hallucination issues while calling tools
    llm_with_tools = llm.bind_tools(
        [ticket_tool], 
        # tool_choice="ticket_tool"  # Forces the model to execute the tool
    )

    if not messages:
        messages = [
            HumanMessage(content=state["query"])
        ]

    response = (PROMPT | llm_with_tools).invoke({
        "query": query,
        "messages": messages # This helps agent to know, it has a tool response in the state
    })

    if response.tool_calls:
        logger.debug("Tool call deteched")

        
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            logger.debug(f"The LLM wants to call the tool: {tool_name}")

        return Command(
            update={
                "messages": [response]
            },
            goto="tools"
        )
    
    return Command(
        update={
            "messages": [response]
        },
        goto="synthesizer"
    )


def synthesizer_agent(state: AgentState, config: RunnableConfig) -> Command[Literal["__end__"]]:
    """Agent, which collects the information provided by the ticket agent."""

    PROMPT = ChatPromptTemplate.from_template(synthesizer_prompt_template)
    llm, _, _ = get_runtime(config)

    retrieved_docs = state["messages"][-1].content
    query = state["query"]

    logger.info("Synthesizer Agent")

    response = (PROMPT | llm | StrOutputParser()).invoke({
        "query": query,
        "docs": retrieved_docs
    })

    return Command(
        update={
            "final_answer": response,
            "messages": [HumanMessage(query), AIMessage(response)]
        },
        goto=END
    )
