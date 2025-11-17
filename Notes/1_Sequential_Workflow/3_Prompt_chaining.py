from langgraph.graph import StateGraph, START, END # ignore
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI



model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0)


class LLMState(TypedDict):
            title: str
            outline: str
            content: str
            
def generate_outline(state: LLMState) -> str:
            title = state['title']
            
            prompt = f"Generate a detailed outline for a blog post titled '{title}'."
            
            response = model.invoke(prompt).content
            state['outline'] = response
            return state


def generate_content(state: LLMState) -> str:
            outline = state['outline']
            
            prompt = f"Generate content for the following outline: {outline}"
            
            response = model.invoke(prompt).content
            state['content'] = response
            return state


graph = StateGraph(LLMState)

graph.add_node('generate_outline',generate_outline)

graph.add_node('generate_content',generate_content)

graph.add_edge(START, 'generate_outline')
graph.add_edge('generate_outline', 'generate_content')
graph.add_edge('generate_content', END)

workflow = graph.compile()

initial_state = {'title': "About conjuring universe"}

final_state = workflow.invoke(initial_state)
print(f"Title: {final_state['title']}\n Outline: {final_state['outline']}\n Content: {final_state['content']}")