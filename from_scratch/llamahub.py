from llama_index.core.llama_dataset import download_llama_dataset

dataset, documents = download_llama_dataset("BlockchainSolanaDataset", "./data/solana/")
print(dataset.to_pandas().head())
