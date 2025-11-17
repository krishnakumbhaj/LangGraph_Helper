from langgraph.graph import StateGraph, START, END # ignore
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI


model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="AIzaSyBxd-XDd7Lrp6pItGaXjBTFczW-keIdhTo", temperature=0)


class BatsmanState(TypedDict):
            runs: int
            balls: int
            fours: int
            sixes: int
            
            sr: float
            bpb: float
            boundry_percentage: float
            summary: str
            
            

def calculate_sr(state: BatsmanState) -> BatsmanState:
            runs = state['runs']
            balls = state['balls']
            sr = (runs / balls) * 100
            return {'sr': sr}
def calculate_bpb(state: BatsmanState) -> BatsmanState:
            runs = state['runs']
            balls = state['balls']
            bpb = runs / balls if balls > 0 else 0
            return {'bpb': bpb}

def calculate_boundry_percentage(state: BatsmanState) -> BatsmanState:
            runs = state['runs']
            fours = state['fours']
            sixes = state['sixes']
            boundary_runs = (fours * 4) + (sixes * 6)
            boundry_percentage = (boundary_runs / runs) * 100 if runs > 0 else 0
            return {'boundry_percentage': boundry_percentage}

def summary(state: BatsmanState) -> BatsmanState:
            sr = state['sr']
            bpb = state['bpb']
            boundry_percentage = state['boundry_percentage']
            
            prompt = f"Provide a brief summary of a batsman's performance with a strike rate of {sr}, balls per run of {bpb}, and boundary percentage of {boundry_percentage}."
            
            response = model.invoke(prompt).content
            state['summary'] = response
            return state

graph = StateGraph(BatsmanState)

graph.add_node('calculate_sr', calculate_sr)
graph.add_node('calculate_bpb', calculate_bpb)
graph.add_node('calculate_boundry_percentage', calculate_boundry_percentage)
graph.add_node('summary', summary)


graph.add_edge(START, 'calculate_sr')
graph.add_edge(START, 'calculate_bpb')
graph.add_edge(START, 'calculate_boundry_percentage')
graph.add_edge('calculate_sr', 'summary')
graph.add_edge('calculate_bpb', 'summary')
graph.add_edge('calculate_boundry_percentage', 'summary')
graph.add_edge('summary', END)
workflow = graph.compile()

initial_state = {'runs': 120, 'balls': 80, 'fours': 10, 'sixes': 5}

final_state = workflow.invoke(initial_state)

print(f"Runs: {final_state['runs']}\n Balls: {final_state['balls']}\n Fours: {final_state['fours']}\n Sixes: {final_state['sixes']}\n Strike Rate: {final_state['sr']}\n Balls Per Run: {final_state['bpb']}\n Boundary Percentage: {final_state['boundry_percentage']}\n Summary: {final_state['summary']}")
