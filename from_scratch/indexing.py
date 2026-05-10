from llama_index.core import SimpleDirectoryReader
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import VectorStoreIndex

reader = SimpleDirectoryReader(input_files=["data/butterfly.txt"])
documents = reader.load_data()
print(documents)

llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")

vector_index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
q_engine = vector_index.as_query_engine(llm)

print(q_engine.query("What about this text?"))
