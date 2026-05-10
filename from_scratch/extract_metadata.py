import nest_asyncio

from llama_index.core import SimpleDirectoryReader
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import TokenTextSplitter
from llama_index.llms.ollama import Ollama
from llama_index.core.extractors import (
    QuestionsAnsweredExtractor,
    TitleExtractor,
)


nest_asyncio.apply()

llm = Ollama(model="deepseek-r1:8b", request_timeout=600)

text_splitter = TokenTextSplitter(separator=" ", chunk_size=100, chunk_overlap=10)
extractors = [TitleExtractor(nodes=5, llm=llm),
              QuestionsAnsweredExtractor(questions=2, llm=llm) ]

transformations = [text_splitter] + extractors

documents = SimpleDirectoryReader(input_files=["data/butterfly.txt"]).load_data()

pipline = IngestionPipeline(transformations=transformations)
nodes = pipline.run(documents=documents)

print(nodes)

print(nodes[0].metadata)

