from langgraph.graph  import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict,Literal, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from langchain_core.messages import BaseMessage, HumanMessage


check_pointer = MemorySaver()

model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0.7)

class ChatState(TypedDict):
            
            messages: Annotated[list[BaseMessage], add_messages]
            
graph = StateGraph(ChatState)

def chat_node(state: ChatState) -> ChatState:
            messages = state['messages']
            response = model.invoke(messages)
            return {'messages': [response]}

graph.add_node('chat_node',chat_node)

graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

workflow = graph.compile(check_pointer=check_pointer)

# initial_state = {'messages': [HumanMessage(content="Tell me what is the meaning of the M Badging in any of the BMW cars? also explain M3, M4 etc.")]}
# result = workflow.invoke(initial_state)

thread_id = '1'

while True:
            user_input = input("User: ")
            print(f"User: {user_input}")
            
            if user_input.lower() in ['exit', 'quit']:
                print("Exiting chat.")
                break
            config = {'configurable': {'thread_id': thread_id}}
            
            response = workflow.invoke({'messages': [HumanMessage(content=user_input)]}, config=config)
            ai_message = response['messages'][0]
            print(f"AI: {ai_message.content}")
