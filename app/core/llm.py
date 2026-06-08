from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv


load_dotenv()

llm = ChatOpenAI(
    api_key=os.getenv("MY_API_KEY"),
    base_url=os.getenv("MY_BASE_URL"),
    model=os.getenv("MY_MODEL_NAME"),
    temperature=0.2,
    max_tokens=1024
)