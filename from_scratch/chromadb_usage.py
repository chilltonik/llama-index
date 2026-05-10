import chromadb
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext

# Documents
reader = SimpleDirectoryReader(input_files=["data/butterfly.txt"])
documents = reader.load_data()

# Models
llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# Chromadb
db = chromadb.PersistentClient(path="./new_chromadb")
chroma_collection = db.get_or_create_collection("quick_start")

vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents(
    documents, storage_context, embed_model=embed_model
)

# Query engine
query_engine = index.as_query_engine(llm=llm)
response = query_engine.query("What about this text?")
print(response)
