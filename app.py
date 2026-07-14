
from fastapi import FastAPI, HTTPException
from configs.logger import setup_logger
from configs.config import (
    openAI_key, 
    chat_model, 
    embedding_model, 
    PERSIST_DIR, 
    COLLECTION_NAME,
    REDIS_HOST,
    REDIS_PORT
)
from contextlib import asynccontextmanager
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from workflow.build_graph import build_graph
# from redis.asyncio import ConnectionPool
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
# from langgraph.checkpoint.redis.ashallow import AsyncShallowRedisSaver 
import redis.asyncio as aioredis
from uuid import uuid4
from langgraph.types import Command
from datamodel import UserQuery
from configs.config import MAX_ATTEMPT
from langchain_core.messages import HumanMessage

logger = setup_logger("app")

REDIS_URL = f"redis://{REDIS_HOST}:{REDIS_PORT}"

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Every distributed FastAPI instance boots independently."""

    logger.info("Lifespan initiated !!")
    app.state.llm = ChatOpenAI(temperature=0.2, model=chat_model, api_key=openAI_key)
    app.state.embedding_model = OpenAIEmbeddings(api_key=openAI_key, model=embedding_model)

    app.state.vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=app.state.embedding_model,
        persist_directory=PERSIST_DIR
    )

    coll_count = app.state.vector_store._collection.count()
    logger.info(f"Loaded vector store with {coll_count} documents.")

    # 1. Initialize a highly concurrent Redis Connection Pool
    # max_connections prevents the distributed app from overwhelming your Redis server
    # So, when if new request comes as 51th, then it waits for fraction of time and then execute
    # Also, it makes sure no new redis connection everytime
    
    # 2. Instantiate the Async Redis checkpointer using the shared pool
    # ttl is used for two purpose:
    # - Remove already completed graph thread
    # - Remove threads where graph execution stopped abruptly and stata_snapshot still persist in memory
    checkpointer = AsyncRedisSaver(
        REDIS_URL,
        connection_args={
            "max_connections": 50,
            "decode_responses": False, # Keeps binary serialization blobs intact
        },
        ttl={"default_ttl": 60 * 24, "refresh_on_read": True}
    )
    # AsyncShallowRedisSaver over AsyncRedisSaver, as it is lighweighted and langgraph already takes care of chat_history using messages

    # 3. Creates redis db search index, so that it doesn't have search all the keys to find the right one.
    # In prod, if not implemented it throw error as:
    # - Using async call aget_state(), it queries the index and locate the exact checkpointer tuple.
    # - Using async call ainvoke(), it uses index for Writes, Resume and Fork.
    await checkpointer.asetup()
    logger.info("Redis checkpointer search indexes successfully configured.")

    # Each instance initializes a shared Redis connection pool.
    app.state.graph = build_graph(checkpointer=checkpointer)

    yield
    
    logger.warning("Distributed redis worker connection dropped.")
    logger.warning("App shutdown !!")

app = FastAPI(lifespan=lifespan)

@app.get("/")
def get_health():
    return {"status": "ok"}

@app.post("/chat")
async def chat_completion(payload: UserQuery):

    # if input_fn is None:
    #     input_fn = lambda prompt: input("\nAgent ask: {prompt}\n You: ").strip()

    thread_id = payload.thread_id or str(uuid4().hex)

    config = {
        "configurable": {
            "thread_id": thread_id,
            "llm": app.state.llm,
            "vector_store": app.state.vector_store
        }
    }

    # This will get a snapshot of current graph state and use it when interrupt happens
    # So when interrupt happens, checkpointer memory stores the binary blob and thread_id as key to resume again
    # This is a good practice in prod, as for distributed systems the state can be resumed on any instance/pod using centralized checkpointer memory
    # Snapshot gets its data by making a fresh query directly to the checkpointer memory
    state_snapshot = await app.state.graph.aget_state(config)

    _hitl_attempt = (
        (state_snapshot.metadata or {}).get("hitl_attempt", 0)
        if state_snapshot and state_snapshot.values
        else 0
    )

    config["metadata"] = {**config.get("metadata", {}), "hitl_attempt": _hitl_attempt}
    

    # When a graph is running normally and completes, state_snapshot.next is an empty tuple ()
    # But now, it is holding (router,) node in queue
    if state_snapshot.next and state_snapshot.tasks and state_snapshot.tasks.interrupts:
        question = state_snapshot.tasks.interrupts.value

        # For terminal
        # user_answer = input_fn(question)

        #For FastAPI
        user_answer = payload.query

        logger.info("HITL Question asked: assistant=%r", question)
        logger.info("HITL resume: user_answer=%r", user_answer)
        result = await app.state.graph.ainvoke(Command(resume=user_answer), config=config)
    else:
        # Fresh Flow invocation
        _previous_messages = (
            state_snapshot.values.get("messages", [])
            if state_snapshot and state_snapshot.values
            else []
        )

        # print(state_snapshot.values.keys())
        # dict_keys([
        #     'query',
        #     'messages',
        #     'final_answer',
        #     'task',
        #     'route'
        # ])

        _current_metadata = (
            state_snapshot.metadata
            if state_snapshot and state_snapshot.metadata
            else {}
        )

        _hitl_attempt = _current_metadata.get("hitl_attempt", 0)

        _has_existing_state = bool(
            state_snapshot and state_snapshot.values
        )

        _is_reset_due_to_hitl = (
            _has_existing_state and
            _hitl_attempt >= MAX_ATTEMPT
        )

        _is_fresh_query = (
            not _has_existing_state or
            _is_reset_due_to_hitl
        )

        result = await app.state.graph.ainvoke(
            {
                "query": payload.query,
                "messages": []
                if _is_fresh_query
                else [*_previous_messages, HumanMessage(content=payload.query)],
                "final_answer": "",
                "task": None,
                "route": None
            },
            config=config
        )

    # result await completed, unaware of the graph state, need to check the snapshot 
    # to know if it again interrupted or completed.

    # ───────────────────────────────────────────────────────────────────
    # POST-RUN VALIDATION (The Output Checks)
    # ───────────────────────────────────────────────────────────────────
    # Now that the graph has finished running (either from a start or a resume),
    # let's look at Redis AGAIN to see where it stopped *this* time.

    post_run_snapshot = await app.state.graph.aget_state(config)

    if post_run_snapshot.tasks and post_run_snapshot.tasks.interrupts:
        _question = post_run_snapshot.tasks.interrupts.value

        _configurable = post_run_snapshot.configurable
        _thread_id = _configurable.get("thread_id")

        logger.error("Graph execution halted due to a human interrupt.")

        return{
            "question": _question,
            "thread_id": _thread_id,
            "status": 200
        }
    elif post_run_snapshot.next:
        # A node is pending, but there is NO interrupt payload! This means a crash occurred.
        # This can happen, when your any exception occured which was not handled due to which snapshot fo the state exist
        # So, to clean way to tell server that graph flow faield but snapshot exists.
        logger.error("Graph execution halted due to a node crash or uncaught exception, not a human interrupt.")
        raise HTTPException(status_code=500, detail="Internal agent execution failed.")
    else:
        # Normal completion path
        logger.info("Graph completed execution smoothly without hitting any loops.")

        answer = result.get("final_answer", "")
        
        _metadata = config["metadata"]
        config["metadata"] = {**_metadata, "hitl_attempt": 0}

        return {
            "final_answer": answer,
            "status": 200
        }

