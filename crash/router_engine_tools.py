from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import VectorStoreIndex, SummaryIndex, SimpleDirectoryReader
from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool, ToolMetadata
from llama_index.core.query_engine import RouterQueryEngine

# Models
llm = Ollama(model="gpt-oss:20b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# Docs
documents = SimpleDirectoryReader(input_files=["data/butterfly.txt"]).load_data()

# Vector q_engine
vector_index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
vector_q_engine = vector_index.as_query_engine(llm)

# Summary q_engine
summary_index = SummaryIndex.from_documents(documents, embed_model=embed_model)
summary_q_engine = summary_index.as_query_engine(llm)

# Tooling
vector_tool = QueryEngineTool(
    vector_q_engine,
    metadata=ToolMetadata(
        name="vector_search",
        description="Useful for searching specific facts"
    )
)

summary_tool = QueryEngineTool(
    summary_q_engine,
    metadata=ToolMetadata(
        name="summary",
        description="Useful for summarizing the entire document"
    )
)

# Query engine
query_engine = RouterQueryEngine.from_defaults(
    [vector_tool, summary_tool],
    select_multi=True,
    verbose=True,
    llm=llm
)

# Querying
response = query_engine.query("What can you say about butterflies? What is mentioned about it's eggs.")
print("ANSWER:", response)

response = query_engine.query("Summarize what you know about butterflies eggs.")
print("ANSWER:", response)
