from langgraph.graph import StateGraph, START, END # ignore
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI

class LLMState(TypedDict):
            question: str
            answer: str


model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0)

def ask_llm(state: LLMState) -> str:
            
    question = state['question']
    
    prompt = f"Answer the question {question} in a concise manner."
    
    response = model.invoke(prompt).content
    state['answer'] = response
    return state


graph = StateGraph(LLMState)


graph.add_node('node_of_ask_llm',ask_llm)

graph.add_edge(START, 'node_of_ask_llm')
graph.add_edge('node_of_ask_llm', END)


workflow = graph.compile()

initial_state = {'question': "What is the name of the demon in the conjuring universe?"}

final_state = workflow.invoke(initial_state)

print(f"Question: {final_state['question']}\n Answer: {final_state['answer']}")
