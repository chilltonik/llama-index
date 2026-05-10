from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool


def multiply(a: float, b: float) -> float:
    """Multiplying two numbers"""
    return a*b

llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")

documents = SimpleDirectoryReader(input_files=["data/butterfly.txt"]).load_data()

vector_index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
q_engine = vector_index.as_query_engine(llm)

print(q_engine.query("What about this text?"))

tool = QueryEngineTool.from_defaults(
    q_engine,
    name="butterfly",
    description="RAG engine based on butterflyes info"
)

mult_tool = FunctionTool.from_defaults(fn=multiply)
agent = ReActAgent.from_tools([mult_tool, tool], llm=llm, verbose=True)

response = agent.chat("What is 3*5")
print(response)

response = agent.chat("What is the butterfly")
print(response)
