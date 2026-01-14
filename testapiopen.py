import os
from openai import OpenAI
from dotenv import load_dotenv

# Load biến môi trường từ file .env
load_dotenv()

# Lấy API key
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("❌ OPENAI_API_KEY chưa được thiết lập. Kiểm tra file .env")

# Khởi tạo OpenAI client
client = OpenAI(api_key=api_key)

# Kiểm tra bằng cách liệt kê model
try:
    response = client.models.list()
    print("✅ OpenAI API key hoạt động bình thường!")
    print("Danh sách model khả dụng:")
    for model in response.data:
        print("-", model.id)
except Exception as e:
    print("❌ Lỗi khi gọi OpenAI API:", e)
