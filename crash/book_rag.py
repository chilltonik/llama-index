from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.settings import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import StorageContext, load_index_from_storage

Settings.llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
_ = Settings.llm.complete("ping")

documents = SimpleDirectoryReader("data").load_data()

# calculate
# index = VectorStoreIndex.from_documents(documents)
# index.storage_context.persist(persist_dir="storage")

# load
storage_context = StorageContext.from_defaults(persist_dir="storage")
index = load_index_from_storage(storage_context)

query_engine = index.as_query_engine()

response = query_engine.query("What is the name of this article?")
print(response)
