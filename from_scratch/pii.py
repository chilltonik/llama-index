from llama_index.core.postprocessor import (PIINodePostprocessor, NERPIINodePostprocessor)
from llama_index.llms.ollama import Ollama
from llama_index.core.schema import TextNode, NodeWithScore


llm = Ollama(model="gpt-oss:20b", request_timeout=600)

# Documents
text = ("""
Hello, Pablo Escobar, i'd like to invite you to my birthday party into Stokgolm.
It will be at Saturday 17 of March, street Humbro 17/5. I'll be wailing for you.

With Regards, Trump.

P.S.from_tools
Don't miss you card account: 0000-4544-3323-5667.
""")
# node = TextNode(text=text)
#
#
# processor = PIINodePostprocessor(llm=llm)
# new_nodes = processor.postprocess_nodes([NodeWithScore(node=node)])
#
# print(new_nodes[0].get_text())
# print(new_nodes[0].node.metadata["__pii_node_info__"])

# No llm steroids, but it's torch steroids
from llama_index.core.postprocessor import NERPIINodePostprocessor
from llama_index.core.schema import TextNode, NodeWithScore

node = TextNode(text=text)

processor = NERPIINodePostprocessor(
    pii_entities=None,   # или список: ["PERSON","GPE","CARDINAL",...]
    mask_mode="hash",    # "hash" | "remove" | "replace"
    mask_token="[PII]"   # если mask_mode="replace"
)
new_nodes = processor.postprocess_nodes([NodeWithScore(node=node)])
print(new_nodes[0].get_text())
print(new_nodes[0].node.metadata.get("__pii_node_info__", {}))


