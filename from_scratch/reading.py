from llama_index.core import SimpleDirectoryReader

# Text
reader = SimpleDirectoryReader(input_files=["data/butterfly.txt"])
documents = reader.load_data()

print(documents)

# folder
documents = SimpleDirectoryReader("data").load_data()
print(len(documents))
