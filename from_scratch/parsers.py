from llama_parse import LlamaParse

# LlamaCloud api key is required
documents = LlamaParse(result_type='text').load_data("data/article.pdf")

print(type(documents), len(documents), documents)

