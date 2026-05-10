from llama_index.core.llama_dataset import download_llama_dataset
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import VectorStoreIndex
import tqdm
from llama_index.core.llama_pack import download_llama_pack
from llama_index.core.evaluation import FaithfulnessEvaluator
import nest_asyncio

dataset, documents = download_llama_dataset("BlockchainSolanaDataset", "./data/solana/")
print(dataset.to_pandas().head())

llm = Ollama(model="deepseek-r1:8b", request_timeout=600)
embed_model = OllamaEmbedding(model_name="nomic-embed-text")

index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
query_engine = index.as_query_engine(llm=llm)

RagEvaluatorPack = download_llama_pack("RagEvaluatorPack", "./rag_evaluator_pack")
rag_evaluator_pack = RagEvaluatorPack(
    rag_dataset=dataset,
    query_engine=query_engine,
    judge_llm=llm,
    embed_model=embed_model,
)

evaluator_model = FaithfulnessEvaluator(llm=llm)

nest_asyncio.apply()

response = query_engine.query("What about this text?")
print(response)

eval_result = evaluator_model.evaluate_response(response)
print(eval_result.response)
