from llama_index.llms.ollama import Ollama
from llama_index.tools.yahoo_finance import YahooFinanceToolSpec
from llama_index.core.tools import FunctionTool
from llama_index.core.agent import ReActAgent


def multiply(a: float, b: float) -> float:
    """Multiplying two numbers"""
    return a*b

llm = Ollama(model="deepseek-r1:8b", request_timeout=600)

finances_tools = YahooFinanceToolSpec().to_tool_list()

multiply_tool = FunctionTool.from_defaults(fn=multiply)

finances_tools.extend([multiply_tool])

agent = ReActAgent.from_tools(finances_tools, llm=llm, max_iterations=5, verbose=True)

response = agent.chat("What is 3*5")
print(response)

response = agent.chat("What is the current weather in sf?")
print(response)
