
from langgraph.checkpoint.memory import MemorySaver
from workflow.build_graph import build_graph

# 1. Initialize your graph
mock_checkpointer = MemorySaver()
graph = build_graph(checkpointer=mock_checkpointer)

# 2. Extract the Mermaid code and save it to a file
try:
    # Get the raw text representation of the graph
    mermaid_code = graph.get_graph().draw_mermaid()
    
    # Write it out wrapped inside markdown code blocks
    with open("mermaid.md", "w", encoding="utf-8") as f:
        f.write("```mermaid\n")
        f.write(mermaid_code)
        f.write("\n```\n")
        
    print("Successfully created 'mermaid.md'!")
    
except Exception as e:
    print(f"Failed to generate and save Mermaid file: {e}")
