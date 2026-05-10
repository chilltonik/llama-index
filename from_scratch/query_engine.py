from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, SummaryIndex

reader = SimpleDirectoryReader(input_files=["data/butterfly.txt"])
documents = reader.load_data()

llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")

index = SummaryIndex.from_documents(documents, embed_model=embed_model)
query_engine = index.as_query_engine(llm=llm)

response = query_engine.query("What about this text?")
print(response)
