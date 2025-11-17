from langgraph.graph  import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict,Literal, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0.7)

class JokeState(TypedDict):

            topic: str
            joke: str
            expalnation: str

def generate_joke(state: JokeState) -> JokeState:

            prompt = f"Tell me a joke about {state['topic']} and explain it."
            
            response = model.invoke(prompt).content
            
            return {'joke':response}

def explain_joke(state: JokeState) -> JokeState:
            prompt = f"Explain the following joke: {state['joke']}"
            
            response = model.invoke(prompt).content
            
            return {'explanation':response}

graph = StateGraph(JokeState)

graph.add_node('generate_joke',generate_joke)
graph.add_node('explain_joke',explain_joke)

graph.add_edge(START, 'generate_joke')

graph.add_edge('generate_joke', 'explain_joke')

graph.add_edge('explain_joke', END)

# Persistence setup

check_pointer = InMemorySaver()

workflow = graph.compile(checkpointer=check_pointer)

config = {'configurable': {'thread_id': '1'}}

result = workflow.invoke({'topic': 'pizza'}, config=config)

print(result)


storing_thread = workflow.get_state(config)