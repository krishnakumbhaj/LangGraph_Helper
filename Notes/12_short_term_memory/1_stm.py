from langgraph.graph import StateGraph, START, MessagesState
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI()



def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}





builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")

graph = builder.compile()


graph.invoke({"messages": [{"role": "user", "content": "Hi! My name is Nitish."}]})

graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]})


def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(MessagesState)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")


from langgraph.checkpoint.memory import InMemorySaver


checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
config = {"configurable": {"thread_id": "thread-1"}}
config2 = {"configurable": {"thread_id": "thread-2"}}
graph.invoke({"messages": [{"role": "user", "content": "Hi! My name is Nitish."}]}, config)



graph.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config2)


snap = graph.get_state(config)
vals = snap.values
for m in vals.get("messages", []):
        print("-", type(m).__name__, ":", m.content)
        
        