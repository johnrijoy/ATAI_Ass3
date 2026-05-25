
import os
from dotenv import load_dotenv
from ollama import Client
from ollama import ResponseError

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_TEMP = float(os.getenv("OLLAMA_TEMP", '0.2'))

client = Client(host=OLLAMA_BASE_URL)

models_response = client.list()

models = [
    model["model"]
    for model in models_response.get("models", [])
]

print(models)

###########################3

client.pull('llama3.1:8b')
client.pull('llama3.2:3b')
client.pull('qwen3:8b')

############################3

models_response = client.list()

models = [
    model["model"]
    for model in models_response.get("models", [])
]

print(models)