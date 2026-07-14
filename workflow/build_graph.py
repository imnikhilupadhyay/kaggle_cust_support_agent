
from configs.logger import setup_logger
from langgraph.graph import StateGraph, START, END
from workflow.state_graph import State
from workflow.router import router
from workflow.agents import general_agent, ticket_search_agent, synthesizer_agent, custom_tools_call
from langgraph.checkpoint.memory import MemorySaver


logger = setup_logger("build_graph")

def build_graph(checkpointer) -> StateGraph:
    builder = StateGraph(State)

    builder.add_node("router", router)
    builder.add_node("general_agent", general_agent)
    builder.add_node("ticket_search_agent", ticket_search_agent)
    builder.add_node("synthesizer", synthesizer_agent)

    builder.add_node("tools", custom_tools_call)

    builder.add_edge(START, "router")
    builder.add_edge("synthesizer", END)
    builder.add_edge("tools", "ticket_search_agent")

    graph = builder.compile(checkpointer=checkpointer)
    return graph

def get_runtime(config: dict):
    configurable = config.get("configurable", {})
    return configurable["llm"], configurable["thread_id"]
