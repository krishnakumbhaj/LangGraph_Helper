
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.messages import RemoveMessage


load_dotenv()

model = ChatOpenAI()

def chat(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}



def delete_old_messages(state: MessagesState):
    msgs = state["messages"]

    # if more than 10 messages, delete the earliest 6
    if len(msgs) > 10:
        to_remove = msgs[:6]
        return {"messages": [RemoveMessage(id=m.id) for m in to_remove]}

    return {}


builder = StateGraph(MessagesState)
builder.add_node("chat", chat)
builder.add_node("cleanup", delete_old_messages)
builder.add_edge(START, "chat")
builder.add_edge("chat", "cleanup")   # run deletion after each response
builder.add_edge("cleanup", "__end__")



graph = builder.compile(checkpointer=InMemorySaver())



config = {"configurable": {"thread_id": "t1"}}
# Run multiple turns

graph.invoke({"messages": [{"role": "user", "content": "Hi, I'm Nitish"}]}, config)

graph.invoke({"messages": [{"role": "user", "content": "Tell me about LangGraph"}]}, config)

graph.invoke({"messages": [{"role": "user", "content": "Now explain checkpointers"}]}, config)

graph.invoke({"messages": [{"role": "user", "content": "What is Langchain"}]}, config)

graph.invoke({"messages": [{"role": "user", "content": "What is Quantum Mechanics"}]}, config)

graph.invoke({"messages": [{"role": "user", "content": "What is Gen AI"}]}, config)

graph.invoke({"messages": [{"role": "user", "content": "What is my name"}]}, config)





# {'messages': [HumanMessage(content='What is Langchain', additional_kwargs={}, response_metadata={}, id='24983a35-def0-4c1e-820f-6fc8b65d517e'),
#   AIMessage(content='I am not familiar with any specific technology or platform called Langchain. It is possible that it may refer to a project, company, or concept that is not widely known or recognized. If you can provide more context or details about Langchain, I may be able to offer more information or insights.', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 60, 'prompt_tokens': 271, 'total_tokens': 331, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrXWRvjfysNV0oqwNAayRqDoDwTib', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b6208-6fd0-72c0-b694-e8a8f9761c51-0', usage_metadata={'input_tokens': 271, 'output_tokens': 60, 'total_tokens': 331, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}),
#   HumanMessage(content='What is Quantum Mechanics', additional_kwargs={}, response_metadata={}, id='e4d68c4b-7dfc-40bf-ae42-e1f6f1e90430'),
#   AIMessage(content='Quantum mechanics is a fundamental theory in physics that describes the behavior of particles at the microscopic scale, where classical physics principles no longer apply. It is a branch of physics that deals with the nature and properties of matter and energy at the atomic and subatomic levels.\n\nQuantum mechanics introduced several groundbreaking concepts, such as wave-particle duality, quantization of energy, superposition, and entanglement, which fundamentally changed our understanding of the universe. It provides a mathematical framework to describe the behavior of particles, waves, and interactions in the quantum realm.\n\nQuantum mechanics has led to the development of quantum technologies, such as quantum computing, quantum cryptography, and quantum sensors, which have the potential to revolutionize various fields, including information technology, cryptography, and material science.', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 156, 'prompt_tokens': 343, 'total_tokens': 499, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrXWSNoPBrpC8jkxDCNvpLvK182Hh', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b6208-73ce-7fb3-a76c-069e0088bc45-0', usage_metadata={'input_tokens': 343, 'output_tokens': 156, 'total_tokens': 499, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}),
#   HumanMessage(content='What is Gen AI', additional_kwargs={}, response_metadata={}, id='f00ce395-d9e0-42d9-a5a1-bd8ddcf215ce'),
#   AIMessage(content='"Gen AI" refers to a concept related to the next generation of artificial intelligence systems that are expected to be more advanced, adaptable, and capable of autonomous learning and decision-making. Gen AI is envisioned to be a more general artificial intelligence that can perform a wide range of tasks across different domains, rather than being limited to specific applications or narrow tasks.\n\nGen AI systems are expected to possess more human-like cognitive abilities, such as reasoning, creativity, and emotional intelligence, allowing them to interact more naturally with humans and adapt to dynamic and complex environments. They are also anticipated to be able to learn from limited data, generalize from previous experiences, and transfer knowledge across different domains.\n\nWhile Gen AI is still a conceptual vision, researchers and developers are working towards creating more sophisticated and versatile artificial intelligence technologies that can advance the capabilities of AI systems beyond the current state-of-the-art.', additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 173, 'prompt_tokens': 511, 'total_tokens': 684, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrXWUumQzQ5KYhvVzzU6cCPYKb3Cv', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b6208-7bd1-7d62-aba2-6d320fe5022c-0', usage_metadata={'input_tokens': 511, 'output_tokens': 173, 'total_tokens': 684, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}),
#   HumanMessage(content='What is my name', additional_kwargs={}, response_metadata={}, id='fb97b8a0-ecb2-47eb-81d2-4811b156ee60'),
#   AIMessage(content="I'm sorry, but I do not know your name. As an AI assistant, I do not have access to personal information unless it has been shared with me during our conversation. If you would like me to address you by a specific name or provide personalized assistance, please let me know.", additional_kwargs={'refusal': None}, response_metadata={'token_usage': {'completion_tokens': 58, 'prompt_tokens': 436, 'total_tokens': 494, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-CrXWWHazNKIPNYsCrekCRn6Rjk8OL', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None}, id='lc_run--019b6208-84a1-76a2-b3aa-8a861265a7f1-0', usage_metadata={'input_tokens': 436, 'output_tokens': 58, 'total_tokens': 494, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}})]}


snap = graph.get_state(config)
print("Stored messages after cleanup:", len(snap.values["messages"]))
# Stored messages after cleanup: 8
 