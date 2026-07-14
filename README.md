
This is a Router Workflow.

It used LangChain and LangGraph as techstack.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	router(router)
	general_agent(general_agent)
	ticket_search_agent(ticket_search_agent)
	synthesizer(synthesizer)
	tools(tools)
	__end__([<p>__end__</p>]):::last
	__start__ --> router;
	general_agent -.-> __end__;
	router -.-> general_agent;
	router -.-> ticket_search_agent;
	synthesizer -.-> __end__;
	ticket_search_agent -.-> synthesizer;
	ticket_search_agent -.-> tools;
	tools -.-> ticket_search_agent;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
