
from typing import Literal
from langgraph.types import Command
from configs.logger import setup_logger
from workflow.state_graph import State, AgentTask
from workflow.prompts import router_prompt_template
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from workflow.utility import get_runtime
from configs.config import MAX_ATTEMPT
from langgraph.types import Command, Send, interrupt
from langgraph.graph import END
from langchain_core.messages import AIMessage

logger = setup_logger("router_workflow")

async def router(
    state: State,
    config: RunnableConfig
) -> Command[Literal["general_agent", "ticket_search_agent"]]:
    """ Workflow Manager of Support Ticket resolution"""

    user_query = state["query"]

    PROMPT = ChatPromptTemplate.from_template(router_prompt_template)

    llm, _, _ = get_runtime(config)

    router_llm = llm.with_structured_output(AgentTask)
    metadata = config.get("metadata", {})

    hitl_attempt = metadata.get("hitl_attempt", 0)

    while hitl_attempt<MAX_ATTEMPT:
        try:
            response: AgentTask = await (PROMPT | router_llm).ainvoke(user_query)
        except Exception as e:
            logger.exception("Router Agent failed, will be defaulting to HiTL: %s", e)

        logger.info("Agent response: %s", response.agent)

        target: list[Send] = []

        if response.agent == "human_review":
            # Since response is a pydantic class of AgentTask, so can't use response.get() directly
            question = response.task_description if response.task_description else "Please provide more context."
            logger.info("HITL interrupt: %r", question)

            hitl_attempt += 1

            # It unpacks metadata dict and update the exact key provided
            # Avoid metadata["hitl_attempt"] = hitl_attempt, as this will only update the local var but langgraph state will not use it
            config["metadata"] = {**metadata, "hitl_attempt": hitl_attempt}

            # If we've hit our ceiling, force exit out of the validation loop
            if hitl_attempt >= MAX_ATTEMPT:
                logger.warning("Max HiTL limit reached. Bypassing further interrupts and closing the chat session.")
                
                return Command(
                    update={
                        "user_query": user_query,
                        "final_answer": "Unable to find the answer, please try after sometime.",
                        "messages": [AIMessage("Unable to find the answer, please try after sometime.")]
                    },
                    goto=END
                )

            # Graph freezes here. When it resumes, user_query gets the input.
            # It bypasses any function return formatting and immediately writes a raw checkpoint record straight into memory.
            user_query = interrupt(question)
            continue

        # If response.agent is a valid worker agent, break out of while loop cleanly
        break

    if response.agent in ["general_agent", "ticket_search_agent"]:

        # Send hides the mainState keys for that particular request and use newly provided state info.
        # Post execution, mainState's messages append the response if you are using reducer.
        # Since AgentState is different from the mainState, Send should have keys which belongs to AgentState.
        # But when we do call Command->update, it automatically pushes in mainState
        target.append(
            Send(response.agent, {
                    "query": user_query,
                    "messages": [],
                    "task_description": response.task_description
                }
            )
        )
    else:
        target.append(
            Send("general_agent", {
                    "query": user_query,
                    "messages": [],
                    "task_description": "Default fallback: Answer using general agent"
                }
            )
        )

    return Command(
        update={
            "task": response.agent,
            "user_query": user_query
        },
        goto=target
    )

