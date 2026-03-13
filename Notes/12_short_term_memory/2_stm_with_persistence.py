from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.postgres import PostgresSaver # type: ignore
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

# Model
llm = ChatOpenAI(model="gpt-4o-mini")
# Node
def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}
# Build graph
builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres"

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    # Run ONCE (creates tables)
    checkpointer.setup()

    graph = builder.compile(checkpointer=checkpointer)

    # Thread 1 (remembers)
    t1 = {"configurable": {"thread_id": "thread-1"}}
    graph.invoke({"messages": [{"role": "user", "content": "Hi, my name is Nitish"}]}, t1)
    out1 = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, t1)
    print("Thread-1:", out1["messages"][-1].content)
    
    
# Thread-1: Your name is Nitish. What else would you like to know or discuss?




with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    # Run ONCE (creates tables)
    checkpointer.setup()

    graph = builder.compile(checkpointer=checkpointer)

    # Thread 2 (fresh)
    t2 = {"configurable": {"thread_id": "thread-2"}}
    out2 = graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, t2)
    
    
    print("Thread-2:", out2["messages"][-1].content)
    
    
# Thread-2: I can't determine your name unless you tell me. If you’d like to share it or ask something else, feel free!

from langgraph.checkpoint.postgres import PostgresSaver # type: ignore

DB_URI = "postgresql://postgres:postgres@localhost:5442/postgres"

t1 = {"configurable": {"thread_id": "thread-1"}}

with PostgresSaver.from_conn_string(DB_URI) as cp:
    g = builder.compile(checkpointer=cp)

    snap = g.get_state(t1)  # <-- pulls from Postgres
    msgs = snap.values.get("messages", [])
    print("Last message:", msgs[-1].content if msgs else None)