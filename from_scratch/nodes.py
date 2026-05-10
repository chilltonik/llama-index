from llama_index.core import SimpleDirectoryReader
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser


embed_model = OllamaEmbedding(model_name="nomic-embed-text")


# Text
documents = SimpleDirectoryReader(input_files=["data/butterfly.txt"]).load_data()

parser = SentenceSplitter(chunk_size=200, chunk_overlap=20)
nodes = parser.get_nodes_from_documents(documents)

# print(nodes[0].get_content())

splitter = SemanticSplitterNodeParser(
    buffer_size=1, breakpoint_percentile_threshold=95, embed_model=embed_model
)

nodes = splitter.get_nodes_from_documents(documents)
print(nodes[0].get_content())

