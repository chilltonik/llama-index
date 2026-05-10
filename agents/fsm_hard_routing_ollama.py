# pip install llama-index llama-index-llms-ollama

from llama_index.core import VectorStoreIndex, Document, Settings, get_response_synthesizer
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

# 0) Ollama
Settings.llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")


# 1) data
docs = [
    Document(text="Reinforcement learning is about agents maximizing reward via interaction..."),
    Document(text="Q-learning uses value iteration with off-policy updates..."),
]
index = VectorStoreIndex.from_documents(docs, embed_model=embed_model)

# 2) Retriever
retriever_engine = index.as_query_engine(similarity_top_k=5)

# 3) Summarizer (поверх LLM + synthesizer)
def summarize_text(text: str) -> str:
    prompt = f"Summarize it meaningfully and briefly (3-5 points):\n\n{text}"
    return Settings.llm.complete(prompt).text.strip()

def summarize_nodes(nodes) -> str:
    # можно собрать текст узлов через ResponseSynthesizer, но для простоты — конкатенация
    joined = "\n\n".join([n.get_content() if hasattr(n, "get_content") else str(n) for n in nodes])
    return summarize_text(joined)

# 4) Жёсткий роутер (правила)
SUMMARIZE_KEYS = ["summary", "summarize"]
RETRIEVE_KEYS  = ["find", "search", "retrieve"]

# TODO: return conditions
def hard_route(query: str) -> str:
    q = query.lower()
    if any(k in q for k in RETRIEVE_KEYS):   return "RETRIEVE_THEN_SUMMARIZE"
    if any(k in q for k in SUMMARIZE_KEYS):  return "SUMMARIZE_ONLY"
    return "RETRIEVE_THEN_SUMMARIZE"

# 5) Оркестрация: исполняем маршрут
def run_pipeline(query: str) -> str:
    route = hard_route(query)

    if route == "SUMMARIZE_ONLY":
        # предполагаем, что пользователь прислал текст в запросе
        # (для продакшена: вытащи сам текст из query отдельным парсером)
        return summarize_text(query)

    if route == "RETRIEVE_THEN_SUMMARIZE":
        retrieved = retriever_engine.retrieve(query)  # список NodeWithScore
        if not retrieved:
            return "[Retrieval FAIL] no docs"
        return summarize_nodes([r.node for r in retrieved])

# 6) Проба
print(run_pipeline("Find any facts about reinforcement learning and summarize it"))
print(run_pipeline("Summarize this text: RL learns agents maximize reward..."))
