#                       start
#                         |
#                      generate
#                         |
#                     evaluate <----------------------\
#                  /           \                      /
#              approved        needs_improvement     /
#                 |                    |            /
#                end                optimize------>/  
#


from langgraph.graph  import StateGraph, START, END

from typing import TypedDict,Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

Generate_model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0)

Evaluator_model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0)

Optimizer_model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0)


# state
class TweetState(TypedDict):
    
    topic: str
    tweet: str
    evaluation: Literal['approved', 'needs_improvement']     
    feedback: str
    iteration: int
    max_iterations: int   
    
class OptimizeState(BaseModel):
            evaluation: Literal['approved', 'needs_improvement'] = Field(description="Evaluation of the tweet")
            feedback: str = Field(description="Feedback on the tweet")    
    

structured_evaluate_model = Evaluator_model.with_structured_output(OptimizeState)

graph = StateGraph(TweetState)

def generate_tweet(state: TweetState) -> TweetState:
            messages = [
            SystemMessage(content="You are a creative social media content generator."),
            HumanMessage(content=f"""Create a tweet about the following topic: {state['topic']}.
                         
            Rules for the tweet:
            - Keep it under 280 characters.
            - Make it engaging and relevant.
            - Use hashtags and mentions where appropriate.""")
            ]
   
            response = Generate_model.invoke(messages)
            return {'tweet': response}

def evaluate_tweet(state: TweetState) -> TweetState:
            messages = [
            SystemMessage(content="You are a critical social media content evaluator."),
            HumanMessage(content=f"""Evaluate the following tweet: {state['tweet']}.
                         
            Criteria for evaluation:
            - Relevance to the topic.
            - Engagement potential.
            - Clarity and conciseness.
                         
            Provide feedback and classify the tweet as either 'approved' or 'needs_improvement'
            
            Auto_reject if:
            -the tweet is more than 280 characters
            -the tweet contains inappropriate content
            -the tweet is off-topic
            
            Respond Only in structured format:
            - evaluation: 'approved' or 'needs_improvement'
            - feedback: one paragraph explaining the strength and weaknesses
            
            
            .""")
            ]
   
            response = structured_evaluate_model.invoke(messages)
            
            return {'evaluation': response.evaluation, 'feedback': response.feedback}


def optimize_tweet(state: TweetState) -> TweetState:
            feedback = state['feedback']
            messages = [
            SystemMessage(content="You are a creative social media content generator."),
            HumanMessage(content=f"""Optimize the following tweet based on the feedback: {feedback}.
                         
            Rules for optimization:
            - Address the feedback points.
            - Maintain engagement and relevance.
            - Keep it under 280 characters.
            - Use hashtags and mentions where appropriate.""")
            ]

            response = Optimizer_model.invoke(messages)
            return {'tweet': response, 'iteration': state['iteration'] + 1}


def route_evaluation(state: TweetState) -> TweetState:
           if state['evaluation'] == 'approved' or state['iteration'] >= state['max_iterations']:
               return 'approved'
           else:
                        return 'needs_improvement'


# nodes
graph.add_node('generate', generate_tweet)
graph.add_node('evaluate', evaluate_tweet)
graph.add_node('optimize', optimize_tweet)


graph.add_edge(START, 'generate')
graph.add_edge('generate', 'evaluate')

graph.add_conditional_edges('evaluate', route_evaluation,{ 'approved': END, 'needs_improvement': 'optimize'})

graph.add_edge('optimize', 'evaluate')


workflow = graph.compile()

initial_state = {'topic': "AI in Healthcare", 'iteration': 0, 'max_iterations': 3}

result = workflow.invoke(initial_state)

print('Tweet Workflow Result:', result)