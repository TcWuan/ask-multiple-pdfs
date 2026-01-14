import requests
import json

# Ollama server URL
OLLAMA_URL = "http://10.197.11.5:11434/api/embeddings"

# Dữ liệu gửi lên
data = {
    "model": "mxbai-embed-large:latest",
    "input": "hello world"
}

# Gửi request
response = requests.post(OLLAMA_URL, headers={"Content-Type": "application/json"}, data=json.dumps(data))

# Xử lý kết quả
result = response.json()
print("Embedding vector length:", len(result.get("embedding", [])))
print("Embedding vector sample:", result.get("embedding", [])[:10])
