from llama_index.core import SimpleDirectoryReader
from llama_index.core import Document

documents = SimpleDirectoryReader(input_files=["data/butterfly.txt"]).load_data()


# default
document1 = Document.example()
print(document1)

text = "gygyg ygygy ihewidjeofh ijih"
document2 = Document(text=text)
print(document2)


document3 = Document(text=text, metadata={'id': 112})
print(document3.metadata)

