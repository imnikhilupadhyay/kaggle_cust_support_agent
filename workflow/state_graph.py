
from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Annotated, List, TypedDict, Literal
from langgraph.graph import add_messages
from langchain_core.messages import AnyMessage


class AgentTask(BaseModel):
    """A single task assigned to a specialist agent"""
    agent: Literal["general_agent", "ticket_search_agent"] = Field(
        description="Which agent handles this task."
    )
    task_description: str = Field(
        description="What the agent should do."
    )

class State(TypedDict):
    """Main State"""
    query: str
    final_answer: str
    route: Literal["general_agent", "ticket_search_agent"]
    task: AgentTask
    messages: Annotated[List[AnyMessage], add_messages]

class AgentState(TypedDict):
    """Agent State"""
    query: str
    task_description: str
    messages: Annotated[List[AnyMessage], add_messages]
    # Reason for not keeping response in the state, as  agentState is a intermediate state
    # and final response is provided by the mainState
    