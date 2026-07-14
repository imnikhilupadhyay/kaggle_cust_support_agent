

def get_runtime(config: dict):
    configurable = config.get("configurable", {})
    return configurable["llm"], configurable["thread_id"], configurable["vector_store"]
