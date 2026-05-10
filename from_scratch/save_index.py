from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.retrievers import VectorIndexRetriever

reader = SimpleDirectoryReader(input_files=["data/butterfly.txt"])
documents = reader.load_data()

llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")

vector_index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)

# Save
save_index_path = "data/storage/"
vector_index.storage_context.persist(persist_dir=save_index_path)

# Load
storage_context = StorageContext.from_defaults(persist_dir=save_index_path)
loaded_index = load_index_from_storage(
    storage_context=storage_context, embed_model=embed_model
)

# Retriever
retriever = VectorIndexRetriever(index=loaded_index, similarity_top_k=5)

# Query engine
query_engine = loaded_index.as_query_engine(llm=llm)
response = query_engine.query("What about this text?")
print(response)
