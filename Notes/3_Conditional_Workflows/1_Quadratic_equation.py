from langgraph.graph import StateGraph, START, END # ignore
from typing import TypedDict, Literal

class QuadraticState(TypedDict):
    a: float
    b: float
    c: float
    equation: str
    discriminant: float
    result: str
    
graph = StateGraph(QuadraticState)

def form_equation(state: QuadraticState) -> QuadraticState:
            equation = f"{state['a']}x^2 + {state['b']}x + {state['c']} = 0"
            return {'equation': equation}

def calculate_discriminant(state: QuadraticState) -> QuadraticState:
            
            discriminant = state['b']**2 - 4*state['a']*state['c']
            return {'discriminant': discriminant}

def real_roots(state: QuadraticState) -> QuadraticState:
            a, b, c = state['a'], state['b'], state['c']
            discriminant = state['discriminant']
            root1 = (-b + discriminant**0.5) / (2*a)
            root2 = (-b - discriminant**0.5) / (2*a)
            result = f"Two real roots: {root1} and {root2}"
            return {'result': result}

def complex_roots(state: QuadraticState) -> QuadraticState:
            a, b, c = state['a'], state['b'], state['c']
            discriminant = state['discriminant']
            real_part = -b / (2*a)
            imaginary_part = (-discriminant**0.5) / (2*a)
            result = f"Two complex roots: {real_part} + {imaginary_part}i and {real_part} - {imaginary_part}i"
            return {'result': result}

def one_root(state: QuadraticState) -> QuadraticState:
            a, b = state['a'], state['b']
            root = -b / (2*a)
            result = f"One real root: {root}"
            return {'result': result}

def check_condition(state: QuadraticState) -> Literal['real_roots', 'one_root', 'complex_roots']:
            discriminant = state['discriminant']
            if discriminant > 0:
                return 'real_roots'
            elif discriminant == 0:
                return 'one_root'
            else:
                return 'complex_roots'

graph.add_node('form_equation', form_equation)
graph.add_node('calculate_discriminant', calculate_discriminant)

graph.add_node('real_roots',real_roots)
graph.add_node('complex_roots',complex_roots)
graph.add_node('one_root',one_root)

graph.add_edge(START, 'form_equation')
graph.add_edge('form_equation', 'calculate_discriminant')

graph.add_conditional_edge('calculate_discriminant', check_condition)
graph.add_edge('real_roots', END)
graph.add_edge('complex_roots', END)
graph.add_edge('one_root', END)

initail_state = {'a': 1, 'b': -3, 'c': 2}
workflow = graph.compile()

final_state = workflow.invoke(initail_state)

print(final_state)  # Output: {'a': 1, 'b': -3, 'c': 2, 'equation': '1x^2 + -3x + 2 = 0', 'discriminant': 1, 'result': 'Two real roots: 2.0 and 1.0'}