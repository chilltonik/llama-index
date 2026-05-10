from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter

# Models
llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")


# Documents
documents = SimpleDirectoryReader(input_files=["data/butterfly.txt"]).load_data()

# Splitter
splitter = SentenceSplitter(chunk_size=200, chunk_overlap=20)
Settings.text_splitter = splitter

# Pre indexing, chunking
nodes = splitter.get_nodes_from_documents(documents)

for i, node in enumerate(nodes[:3]):
    print(f"\n=== Chunk {i+1} ===")
    print(node.text[:200])
    print("--- metadata ---")
    print({
        "node_id": node.id_,
        "start_char_idx": node.start_char_idx,
        "end_char_idx": node.end_char_idx,
        "doc_id": node.ref_doc_id,
        "relationships": list(node.relationships.keys())
    })

# Indexing
index = VectorStoreIndex.from_documents(documents=documents,embed_model=embed_model, transformations=[splitter])

# Post-indexing
docstore = index.docstore
node_ids = list(docstore.docs.keys())
print(f"\nВсего чанков: {len(node_ids)}")

def safe_len_embedding(node):
    emb = getattr(node, "embedding", None)
    return len(emb) if emb is not None else None

for i, node_id in enumerate(node_ids[:3]):
    node = docstore.get_document(node_id)
    print(f"\n=== Chunk {i+1} ===")
    print(node.text[:200])
    print("--- metadata ---")
    print({
        "node_id": node.id_,
        "ref_doc_id": node.ref_doc_id,
        "start_char_idx": getattr(node, "start_char_idx", None),
        "end_char_idx": getattr(node, "end_char_idx", None),
        "embedding_len": safe_len_embedding(node),
        "metadata_keys": list(getattr(node, "metadata", {}).keys()),
    })


# --- Querying ---
query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=5,
    response_mode="compact",
)

question = "What about this text?"
response = query_engine.query(question)

print("\n=== Answer ===")
print(str(response))

print("\n=== Used chunks (source_nodes) ===")
for i, sn in enumerate(response.source_nodes, start=1):
    node = sn.node
    print(f"\n--- Chunk {i} ---")
    print(f"score: {sn.score:.4f}")
    preview = (node.text or "")[:250].replace("\n", " ")
    print(f"text: {preview}...")
    print({
        "node_id": node.id_,
        "ref_doc_id": node.ref_doc_id,
        "start_char_idx": getattr(node, "start_char_idx", None),
        "end_char_idx": getattr(node, "end_char_idx", None),
        "source_path": node.metadata.get("file_path") if getattr(node, "metadata", None) else None,
        "extra_keys": list(node.metadata.keys()) if getattr(node, "metadata", None) else [],
    })
