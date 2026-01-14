import chromadb
import os

# Kết nối với Chroma
CHROMA_DB_PATH = "E://chroma_db"  # Thay đổi nếu đường dẫn khác
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# Lấy danh sách các collection
collections = client.list_collections()
print(f"Các collection hiện có: {collections}")

# Chọn collection bạn muốn xem (ví dụ: collection đầu tiên)
if collections:
    collection_name = collections[0].name
    collection = client.get_collection(name=collection_name)

    # Lấy tất cả dữ liệu trong collection
    results = collection.get(include=["embeddings", "metadatas", "documents"])

    # In kết quả
    print(f"Số lượng vector trong collection: {len(results['ids'])}")
    for i in range(len(results['ids'])):
        print(f"ID: {results['ids'][i]}")
        print(f"Document: {results['documents'][i]}")
        print(f"Metadata: {results['metadatas'][i]}")
        # print(f"Embedding: {results['embeddings'][i]") # Nếu bạn muốn xem embeddings (có thể rất dài)
        print("-" * 20)
else:
    print("Không có collection nào trong Chroma.")