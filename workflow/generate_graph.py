
from langgraph.checkpoint.memory import MemorySaver
from workflow.build_graph import build_graph

# 1. Initialize your graph (mocking the checkpointer for local visualization)
mock_checkpointer = MemorySaver()
graph = build_graph(checkpointer=mock_checkpointer)

# 2. Extract and save the graph structure as an image file
try:
    # Requires optional dependencies: pip install pygraphviz OR pip install grandalf
    png_data = graph.get_graph().draw_mermaid_png()
    
    with open("graph_structure.png", "wb") as f:
        f.write(png_data)
    print("Graph image saved successfully as 'graph_structure.png'!")
    
except Exception as e:
    print(f"Could not generate PNG automatically: {e}")
    # Fallback to Method 2 below if system dependencies are missing

