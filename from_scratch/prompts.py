from llama_index.core import PromptTemplate
from llama_index.core.prompts import ChatPromptTemplate, ChatMessage
from llama_index.llms.ollama import Ollama

llm = Ollama(model="deepseek-r1:8b", request_timeout=120)


# Base
template_text = """Explain the "{topic}" with simple words.
Restriction: no more than {number} sentences.
"""
prompt = PromptTemplate(template_text)

resp1 = llm.predict(prompt, topic="The black hole", number=3)
print("\n=== PromptTemplate ===")
print(resp1)


# Chat
chat_pt = ChatPromptTemplate(
    [
        ChatMessage(role="system", content="You are a clear and concise tutor."),
        ChatMessage(
            role="user",
            content='Explain "{topic}" in {sentences} sentences. Keep it friendly.',
        ),
    ]
)

resp2 = llm.predict(chat_pt, topic="event horizons", sentences=2)

print("\n=== ChatPromptTemplate ===")
print(resp2)


# Stream
print("\n=== stream() ===")
for chunk in llm.stream(chat_pt, topic="gravitational waves", sentences=2):
    print(chunk, end="", flush=True)
print("\n=== end stream ===")


# Chat
messages = [
    {"role": "system", "content": "You are a helpful astrophysics tutor."},
    {
        "role": "user",
        "content": "In two sentences, what is a black hole's accretion disk?",
    },
]

resp3 = llm.chat(messages)
print("\n=== chat() raw messages ===")
print(resp3)
