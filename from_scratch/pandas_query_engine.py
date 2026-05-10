from llama_index.llms.ollama import Ollama
from llama_index.experimental.query_engine.pandas import PandasQueryEngine
import pandas as pd

data = [
    {"city": "London", "country": "United Kingdom", "population": 8982000, "avg_temp_c": 11.0, "is_capital": True},
    {"city": "Birmingham", "country": "United Kingdom", "population": 1141816, "avg_temp_c": 10.2, "is_capital": False},
    {"city": "Manchester", "country": "United Kingdom", "population": 553230, "avg_temp_c": 10.0, "is_capital": False},
    {"city": "Leeds", "country": "United Kingdom", "population": 789194, "avg_temp_c": 9.5, "is_capital": False},
    {"city": "Liverpool", "country": "United Kingdom", "population": 496784, "avg_temp_c": 10.3, "is_capital": False},
    {"city": "Sheffield", "country": "United Kingdom", "population": 556500, "avg_temp_c": 9.6, "is_capital": False},
    {"city": "Bristol", "country": "United Kingdom", "population": 467099, "avg_temp_c": 10.8, "is_capital": False},
    {"city": "Newcastle", "country": "United Kingdom", "population": 302820, "avg_temp_c": 9.0, "is_capital": False},
    {"city": "Nottingham", "country": "United Kingdom", "population": 337100, "avg_temp_c": 9.7, "is_capital": False},
    {"city": "Leicester", "country": "United Kingdom", "population": 368600, "avg_temp_c": 9.9, "is_capital": False},
]

df = pd.DataFrame(data)
print(df)


llm = Ollama(model="deepseek-r1:8b", request_timeout=600)

query_engine = PandasQueryEngine(df=df, llm=llm, verbose=True)
query = query_engine.query("What is the population of the Bristol?")


