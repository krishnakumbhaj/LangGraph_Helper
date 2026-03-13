
from langgraph.graph import MessagesState
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, RemoveMessage
from langgraph.graph import StateGraph, START
from langgraph.checkpoint.memory import InMemorySaver



load_dotenv()


model = ChatOpenAI()
class ChatState(MessagesState):
    summary: str
    
    
    

def summarize_conversation(state: ChatState):

    existing_summary = state["summary"]

    # Build summarization prompt
    if existing_summary:
        prompt = (
            f"Existing summary:\n{existing_summary}\n\n"
            "Extend the summary using the new conversation above."
        )
    else:
        prompt = "Summarize the conversation above."

    messages_for_summary = state["messages"] + [
        HumanMessage(content=prompt)
    ]

    response = model.invoke(messages_for_summary)

    # Keep only last 2 messages verbatim
    messages_to_delete = state["messages"][:-2]

    return {
        "summary": response.content,
        "messages": [RemoveMessage(id=m.id) for m in messages_to_delete],
    }
    
    
    
    
def chat_node(state: ChatState):
    messages = []

    if state["summary"]:
        messages.append({
            "role": "system",
            "content": f"Conversation summary:\n{state['summary']}"
        })

    messages.extend(state["messages"])

    print(messages)

    response = model.invoke(messages)
    return {"messages": [response]}




def should_summarize(state: ChatState):
    return len(state["messages"]) > 6



builder = StateGraph(ChatState)

builder.add_node("chat", chat_node)
builder.add_node("summarize", summarize_conversation)

builder.add_edge(START, "chat")

builder.add_conditional_edges(
    "chat",
    should_summarize,
    {
        True: "summarize",
        False: "__end__",
    }
)

builder.add_edge("summarize", "__end__")


checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)


config = {"configurable": {"thread_id": "t1"}}

def run_turn(text: str):
    out = graph.invoke({"messages": [HumanMessage(content=text)], "summary": ""}, config=config)
    return out



# gives the current version of the state
def show_state():
    snap = graph.get_state(config)
    vals = snap.values
    print("\n--- STATE ---")
    print("summary:", vals.get("summary", ""))
    print("num_messages:", len(vals.get("messages", [])))
    print("messages:")
    
    
    for m in vals.get("messages", []):
        print("-", type(m).__name__, ":", m.content[:80])
        
        
        
run_turn('Quantum Physics')
show_state()

# [HumanMessage(content='Quantum Physics', additional_kwargs={}, response_metadata={}, id='df473619-8d6e-4f11-bb29-e8745cb95f8b')]

# --- STATE ---
# summary: 
# num_messages: 2
# messages:
# - HumanMessage : Quantum Physics
# - AIMessage : Quantum physics, also known as quantum mechanics, is the branch of physics that 
# run_turn('How is Albert Einstien related?')
# show_state()
# [HumanMessage(content='Quantum Physics', additional_kwargs={}, response_metadata={}, id='df473619-8d6e-4f11-bb29-e8745cb95f8b'), AIMessage(content='Quantum physics, also known as quantum mechanics, is the branch of physics that describes the behavior of matter and energy on the smallest scales of atoms and subatomic particles. It is a fundamental theory in physics that explains the behavior of particles and waves at the atomic and subatomic levels.\n\nOne of the key principles of quantum physics is that particles can exist in multiple states at the same time, a concept known as superposition. Another important principle is the idea of quantum entanglement, where particles become correlated in a way that their quantum states are intertwined, even when separated by large distances.\n\nQuantum physics has led to the development of many technologies, such as quantum computing and quantum cryptography, that have the potential to revolutionize the way we process information and secure communications.\n\nHowever, quantum physics also presents many challenges and mysteries that have yet to be fully understood, such as the nature of dark matter and dark energy, the origins of the universe, and the potential implications of quantum mechanics on our understanding of reality.', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 202, 'prompt_tokens': 10, 'total_tokens': 212, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrKLAQk4BSVCMmrCncDKGFwhwEfVw', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b5f03-40b3-7501-9570-cfa8f3696f14-0', usage_metadata={'input_tokens': 10, 'output_tokens': 202, 'total_tokens': 212, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}), HumanMessage(content='How is Albert Einstien related?', additional_kwargs={}, response_metadata={}, id='138977ef-802e-4eba-8afd-7d2dcd9f2837')]

# --- STATE ---
# summary: 
# num_messages: 4
# messages:
# - HumanMessage : Quantum Physics
# - AIMessage : Quantum physics, also known as quantum mechanics, is the branch of physics that 
# - HumanMessage : How is Albert Einstien related?
# - AIMessage : Albert Einstein is closely related to the development of quantum physics through



run_turn('What are some of Einstien"s fampus work')
show_state()



# [HumanMessage(content='Quantum Physics', additional_kwargs={}, response_metadata={}, id='df473619-8d6e-4f11-bb29-e8745cb95f8b'), AIMessage(content='Quantum physics, also known as quantum mechanics, is the branch of physics that describes the behavior of matter and energy on the smallest scales of atoms and subatomic particles. It is a fundamental theory in physics that explains the behavior of particles and waves at the atomic and subatomic levels.\n\nOne of the key principles of quantum physics is that particles can exist in multiple states at the same time, a concept known as superposition. Another important principle is the idea of quantum entanglement, where particles become correlated in a way that their quantum states are intertwined, even when separated by large distances.\n\nQuantum physics has led to the development of many technologies, such as quantum computing and quantum cryptography, that have the potential to revolutionize the way we process information and secure communications.\n\nHowever, quantum physics also presents many challenges and mysteries that have yet to be fully understood, such as the nature of dark matter and dark energy, the origins of the universe, and the potential implications of quantum mechanics on our understanding of reality.', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 202, 'prompt_tokens': 10, 'total_tokens': 212, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrKLAQk4BSVCMmrCncDKGFwhwEfVw', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b5f03-40b3-7501-9570-cfa8f3696f14-0', usage_metadata={'input_tokens': 10, 'output_tokens': 202, 'total_tokens': 212, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}), HumanMessage(content='How is Albert Einstien related?', additional_kwargs={}, response_metadata={}, id='138977ef-802e-4eba-8afd-7d2dcd9f2837'), AIMessage(content='Albert Einstein is closely related to the development of quantum physics through his work on the theory of relativity and his contributions to the field of quantum mechanics. While Einstein is most well-known for his work on relativity, particularly his famous equation E=mc^2, he also made significant contributions to the early development of quantum theory.\n\nOne of Einstein\'s most famous contributions to quantum physics is his explanation of the photoelectric effect, for which he was awarded the Nobel Prize in Physics in 1921. In his explanation of the photoelectric effect, Einstein proposed that light could be thought of as a stream of particles, known as photons, rather than a wave. This explanation helped to lay the foundation for the later development of quantum mechanics.\n\nHowever, despite his contributions to quantum physics, Einstein was also critical of certain aspects of the theory, particularly the probabilistic nature of quantum mechanics and the idea of quantum entanglement. He famously expressed his skepticism of quantum mechanics with his statement "God does not play dice with the universe."\n\nOverall, Einstein\'s work in both relativity and quantum physics has had a profound impact on modern physics and our understanding of the fundamental nature of the universe.', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 236, 'prompt_tokens': 228, 'total_tokens': 464, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrKLTGXeiVzVChQF0mIE74bEBaeRC', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b5f03-8da7-7250-80ab-ef5867799c48-0', usage_metadata={'input_tokens': 228, 'output_tokens': 236, 'total_tokens': 464, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}), HumanMessage(content='What are some of Einstien"s fampus work', additional_kwargs={}, response_metadata={}, id='49f1d57e-4abf-4e60-ab2c-64b1d628464f')]

# --- STATE ---
# summary: 
# num_messages: 6
# messages:
# - HumanMessage : Quantum Physics
# - AIMessage : Quantum physics, also known as quantum mechanics, is the branch of physics that 
# - HumanMessage : How is Albert Einstien related?
# - AIMessage : Albert Einstein is closely related to the development of quantum physics through
# - HumanMessage : What are some of Einstien"s fampus work
# - AIMessage : Some of Albert Einstein's most famous work includes:

# 1. Theory of Relativity: E
# run_turn('Explain special theory of relativity')
# show_state()
# [HumanMessage(content='Quantum Physics', additional_kwargs={}, response_metadata={}, id='df473619-8d6e-4f11-bb29-e8745cb95f8b'), AIMessage(content='Quantum physics, also known as quantum mechanics, is the branch of physics that describes the behavior of matter and energy on the smallest scales of atoms and subatomic particles. It is a fundamental theory in physics that explains the behavior of particles and waves at the atomic and subatomic levels.\n\nOne of the key principles of quantum physics is that particles can exist in multiple states at the same time, a concept known as superposition. Another important principle is the idea of quantum entanglement, where particles become correlated in a way that their quantum states are intertwined, even when separated by large distances.\n\nQuantum physics has led to the development of many technologies, such as quantum computing and quantum cryptography, that have the potential to revolutionize the way we process information and secure communications.\n\nHowever, quantum physics also presents many challenges and mysteries that have yet to be fully understood, such as the nature of dark matter and dark energy, the origins of the universe, and the potential implications of quantum mechanics on our understanding of reality.', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 202, 'prompt_tokens': 10, 'total_tokens': 212, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrKLAQk4BSVCMmrCncDKGFwhwEfVw', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b5f03-40b3-7501-9570-cfa8f3696f14-0', usage_metadata={'input_tokens': 10, 'output_tokens': 202, 'total_tokens': 212, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}), HumanMessage(content='How is Albert Einstien related?', additional_kwargs={}, response_metadata={}, id='138977ef-802e-4eba-8afd-7d2dcd9f2837'), AIMessage(content='Albert Einstein is closely related to the development of quantum physics through his work on the theory of relativity and his contributions to the field of quantum mechanics. While Einstein is most well-known for his work on relativity, particularly his famous equation E=mc^2, he also made significant contributions to the early development of quantum theory.\n\nOne of Einstein\'s most famous contributions to quantum physics is his explanation of the photoelectric effect, for which he was awarded the Nobel Prize in Physics in 1921. In his explanation of the photoelectric effect, Einstein proposed that light could be thought of as a stream of particles, known as photons, rather than a wave. This explanation helped to lay the foundation for the later development of quantum mechanics.\n\nHowever, despite his contributions to quantum physics, Einstein was also critical of certain aspects of the theory, particularly the probabilistic nature of quantum mechanics and the idea of quantum entanglement. He famously expressed his skepticism of quantum mechanics with his statement "God does not play dice with the universe."\n\nOverall, Einstein\'s work in both relativity and quantum physics has had a profound impact on modern physics and our understanding of the fundamental nature of the universe.', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 236, 'prompt_tokens': 228, 'total_tokens': 464, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrKLTGXeiVzVChQF0mIE74bEBaeRC', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b5f03-8da7-7250-80ab-ef5867799c48-0', usage_metadata={'input_tokens': 228, 'output_tokens': 236, 'total_tokens': 464, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}), HumanMessage(content='What are some of Einstien"s fampus work', additional_kwargs={}, response_metadata={}, id='49f1d57e-4abf-4e60-ab2c-64b1d628464f'), AIMessage(content="Some of Albert Einstein's most famous work includes:\n\n1. Theory of Relativity: Einstein's theory of relativity revolutionized the field of physics and introduced the concept that space and time are interconnected and can be affected by gravity. His theory includes two main components - special relativity, which deals with the relationship between space and time in the absence of gravity, and general relativity, which extends this to include the effects of gravity.\n\n2. Mass-Energy Equivalence: Einstein's equation E=mc^2, which states that energy is equal to mass times the speed of light squared, is one of the most famous equations in physics. This equation demonstrates the relationship between mass and energy and has had profound implications for our understanding of nuclear reactions and the potential for harnessing nuclear energy.\n\n3. Photoelectric Effect: As mentioned earlier, Einstein's work on the photoelectric effect demonstrated that light could be thought of as particles, or photons, rather than just waves. This work laid the foundation for the development of quantum mechanics.\n\n4. Brownian Motion: Einstein's analysis of Brownian motion provided evidence for the existence of atoms and molecules, which was a controversial idea at the time. His work on Brownian motion helped to solidify the atomic theory of matter.\n\n5. Bose-Einstein Condensate: While not as well-known as some of his other work, Einstein also made contributions to the field of quantum mechanics with his prediction of the existence of a state of matter known as a Bose-Einstein condensate. This unique state of matter occurs at extremely low temperatures and was first observed experimentally in 1995.\n\nOverall, Einstein's work in physics has had a profound impact on our understanding of the universe and has laid the foundation for many subsequent developments in the field of physics.", additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 360, 'prompt_tokens': 483, 'total_tokens': 843, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrKLpx80W1lQgGBRPCiAd1ulT5KgJ', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b5f03-e2ce-7601-8ccf-d8069e090d09-0', usage_metadata={'input_tokens': 483, 'output_tokens': 360, 'total_tokens': 843, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}), HumanMessage(content='Explain special theory of relativity', additional_kwargs={}, response_metadata={}, id='1ad4172a-d2ef-480f-9253-68bf9966dcf6')]

# --- STATE ---
# summary: The conversation above discusses Quantum Physics and Albert Einstein's contributions to the field. Quantum Physics is the branch of physics that describes the behavior of matter and energy on a small scale, involving atoms and subatomic particles. Albert Einstein made significant contributions to Quantum Physics, including his work on the photoelectric effect and the concept of quantum entanglement. Despite his contributions, Einstein was critical of certain aspects of quantum mechanics. In addition to quantum physics, Einstein is well-known for his work on the theory of relativity, including the theory of special relativity, which revolutionized our understanding of space and time. His famous equation E=mc^2 and his work on Brownian motion are also highlighted. Overall, Einstein's work in physics has had a profound impact on our understanding of the universe and modern physics.
# num_messages: 2
# messages:
# - HumanMessage : Explain special theory of relativity
# - AIMessage : The special theory of relativity, proposed by Albert Einstein in 1905, fundament
 
 