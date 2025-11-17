# llm base conditional workflow

from langgraph.graph import StateGraph, START, END # Ignore
from typing import TypedDict, Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0)

class ReviewState(BaseModel):
            sentiments: Literal['positive', 'negative'] = Field(description="Sentiment of the review")
            
            
structured_model = model.with_structured_output(ReviewState)

prompt = "you are a product review analyzer. Analyze the sentiment of the following review and respond with either 'positive' or 'negative'.\n\nReview: 'This product exceeded my expectations and I am very satisfied with my purchase.'"



class ReplyState(TypedDict):
            review: str
            sentiments: Literal['positive', 'negative']
            diagnosis : str
            response: str

def find_sentiment(state: ReplyState) -> ReplyState:
            review = state['review']
            prompt = f"Analyze the sentiment of the following review and respond with either 'positive' or 'negative'.\n\nReview: '{review}'"
            sentiment = structured_model.invoke(prompt).sentiment
            return {'sentiments': sentiment}

def check_sentiment(state: ReplyState) -> Literal['positive_reply', 'run_diagnosis']:
            sentiment = state['sentiments']
            if sentiment == 'positive':
                return 'positive_reply'
            else:
                return 'run_diagnosis'
    
def positive_response(state: ReplyState) -> ReplyState:
            prompt = f"Write a positive response to the following review: 'This product exceeded my expectations and I am very satisfied with my purchase.'{state['review']}'"
            response = model.invoke(prompt)
            return {'response': response}
        
def run_diagnosis(state: ReplyState) -> ReplyState:
            prompt = f"Analyze the following negative review and provide a diagnosis of the issue: '{state['review']}'"
            diagnosis = structured_model.invoke(prompt)
            return {'diagnosis': diagnosis}
        
def negative_response(state: ReplyState) -> ReplyState:
            prompt = f"Write a negative response to the following review: '{state['review']}'. Address the issue: '{state['diagnosis']}'"
            response = model.invoke(prompt)
            return {'response': response}
graph = StateGraph(ReviewState)

graph.add_node('find_sentiment', find_sentiment)

graph.add_node('positive_reply', positive_response)
graph.add_node('run_diagnosis', run_diagnosis)
graph.add_node('negative_reply', negative_response)

graph.add_edge(START, 'find_sentiment')
graph.add_conditional_edge('find_sentiment', check_sentiment)
graph.add_edge('positive_reply', END)
graph.add_edge('run_diagnosis', 'negative_reply')
graph.add_edge('negative_reply', END)

initial_state = {'review': "This product exceeded my expectations and I am very satisfied with my purchase."}

final_state = graph.run(initial_state)

print(final_state)
# Expected output: {'review': "This product exceeded my expectations and I am very satisfied with