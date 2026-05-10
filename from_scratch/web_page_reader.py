from llama_index.readers.web import SimpleWebPageReader
from IPython.display import Markdown, display

documents = SimpleWebPageReader(html_to_text=True).load_data(
    ["https://docs.llamaindex.ai/en/stable/"]
)

print(len(documents))
display(Markdown(f"<b>{documents}<b>"))
