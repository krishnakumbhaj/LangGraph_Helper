# sequentialForkflow ->  a -> b -> c 


from langgraph.graph import StateGraph, START, END # ignore
from typing import TypedDict

class BMIState(TypedDict):
    weight: float
    height: float
    bmi: float
    category: str

def calculate_bmi(state: BMIState) -> float:
    weight = state['weight']
    height = state['height']
    bmi = weight / (height ** 2)
    state['bmi'] = round(bmi, 2)
    return state

def categorize_bmi(state: BMIState) -> str:
    bmi = state['bmi']
    if bmi < 18.5:
        category = 'Underweight'
    elif 18.5 <= bmi < 24.9:
        category = 'Normal weight'
    elif 25 <= bmi < 29.9:
        category = 'Overweight'
    else:
        category = 'Obesity'
    state['category'] = category
    return state
# step -1  adding state to graph
graph = StateGraph(BMIState)

# creating node
graph.add_node('calculate_bmi', calculate_bmi)
graph.add_node('categorize_bmi', categorize_bmi)

# adding edges
graph.add_edge(START, 'calculate_bmi')
graph.add_edge('calculate_bmi', 'categorize_bmi')
graph.add_edge('categorize_bmi', END)

# initial state
initial_state = {'weight': 70, 'height': 1.75}

# compile and invoke the workflow
workflow = graph.compile()

final_state = workflow.invoke(initial_state)

print(final_state)  # Output: {'weight': 70, 'height': 1.75, 'bmi': 22.86}


# to save the graph as PNG file

graph_png = workflow.get_graph().draw_mermaid_png()
with open('bmi_workflow_graph.png', 'wb') as f:
    f.write(graph_png)
print("Graph saved as 'bmi_workflow_graph.png'")