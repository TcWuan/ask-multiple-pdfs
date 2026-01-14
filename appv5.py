import os
import logging
import tempfile
import hashlib
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
import streamlit as st
from docx import Document
import pandas as pd
from langchain_community.vectorstores import Chroma
from sentence_transformers import CrossEncoder
from ollama import Client
import requests
from retrying import retry
import torch
import time
from openai import OpenAI

# Import UI template từ file htmlTemplates.py (giả sử bạn có)
from htmlTemplates import css, bot_template, user_template

# ========== Cấu hình logging ==========
LOG_FOLDER = "logs"
os.makedirs(LOG_FOLDER, exist_ok=True)
LOG_FILE = os.path.join(LOG_FOLDER, "app_log.txt")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()
    ]
)

# ========== Load biến môi trường ==========
load_dotenv()

# OpenAI API
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY chưa được thiết lập trong file .env")
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Đường dẫn lưu vector DB
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "E://chroma_db")

# Đường dẫn folder dữ liệu gốc
DATA_FOLDER = os.getenv("DATA_FOLDER", "E://data")

# Ollama endpoint
OLLAMA_BASE_URL = "http://10.197.11.5:11434"

# Kích thước vector của nomic-embed-text:v1.5
EXPECTED_DIMENSION = 768

# ========== Kiểm tra GPU ==========
logging.info(f"PyTorch CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    logging.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    logging.warning("No GPU detected, falling back to CPU.")

# ========== Hàm kiểm tra kết nối và mô hình ==========
@retry(stop_max_attempt_number=3, wait_fixed=2000)
def check_ollama_server():
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}", timeout=5)
        if response.status_code == 200:
            logging.info("Kết nối tới Ollama server thành công.")
            return True
        else:
            logging.error(f"Không thể kết nối tới Ollama server: HTTP {response.status_code}")
            return False
    except Exception as e:
        logging.error(f"Lỗi kết nối tới Ollama server {OLLAMA_BASE_URL}: {e}")
        raise

@retry(stop_max_attempt_number=3, wait_fixed=2000)
def check_ollama_model(model_name):
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/show",
            json={"name": model_name},
            timeout=5
        )
        if response.status_code == 200:
            logging.info(f"Mô hình {model_name} đã có sẵn trên server.")
            return True
        else:
            logging.error(f"Mô hình {model_name} không tồn tại. Vui lòng chạy 'ollama pull {model_name}'.")
            return False
    except Exception as e:
        logging.error(f"Lỗi khi kiểm tra mô hình {model_name}: {e}")
        raise

# ========== Hàm OpenAI fallback ==========
def query_openai_fallback(user_question):
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",  # hoặc gpt-4o nếu muốn chất lượng cao hơn
            messages=[
                {"role": "system", "content": "Bạn là trợ lý AI, hãy trả lời câu hỏi chính xác và chi tiết."},
                {"role": "user", "content": user_question},
            ],
            temperature=0.7,
        )
        return response.choices[0].message["content"]
    except Exception as e:
        logging.error(f"Lỗi khi gọi OpenAI fallback: {e}")
        return "Xin lỗi, không thể trả lời câu hỏi này lúc này."

# ========== Các hàm xử lý dữ liệu ==========
def get_all_files(folder_path):
    files = []
    try:
        for filename in os.listdir(folder_path):
            if filename.lower().endswith((".pdf", ".docx", ".xlsx", ".txt")):
                files.append(os.path.join(folder_path, filename))
    except Exception as e:
        logging.error(f"Lỗi khi đọc thư mục {folder_path}: {e}")
        st.error(f"Không thể đọc thư mục {folder_path}: {e}")
    return files

def extract_text_from_file(file_path=None, uploaded_file=None):
    file_name = file_path or (uploaded_file.name if uploaded_file else "unknown")
    try:
        if (file_path and file_path.lower().endswith(".pdf")) or (uploaded_file and uploaded_file.name.lower().endswith(".pdf")):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                if uploaded_file:
                    temp_file.write(uploaded_file.read())
                else:
                    with open(file_path, "rb") as f:
                        temp_file.write(f.read())
                loader = PyMuPDFLoader(temp_file.name)
                docs = loader.load()
            text = "\n".join([doc.page_content for doc in docs])
            os.unlink(temp_file.name)
            return text
        elif (file_path and file_path.lower().endswith(".docx")) or (uploaded_file and uploaded_file.name.lower().endswith(".docx")):
            if uploaded_file:
                doc = Document(uploaded_file)
            else:
                doc = Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs])
        elif (file_path and file_path.lower().endswith(".xlsx")) or (uploaded_file and uploaded_file.name.lower().endswith(".xlsx")):
            if uploaded_file:
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_excel(file_path)
            return df.to_string()
        elif (file_path and file_path.lower().endswith(".txt")) or (uploaded_file and uploaded_file.name.lower().endswith(".txt")):
            if uploaded_file:
                return uploaded_file.read().decode("utf-8")
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read()
        else:
            logging.warning(f"Định dạng file không hỗ trợ: {file_name}")
            return ""
    except Exception as e:
        logging.error(f"Lỗi khi trích xuất text từ file {file_name}: {e}")
        st.warning(f"Không thể trích xuất từ file {file_name}: {e}")
        return ""

def get_text_chunks(text):
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ".", "?", "!", " ", ""],
        )
        return text_splitter.split_text(text)
    except Exception as e:
        logging.error(f"Lỗi khi chia văn bản: {e}")
        st.error(f"Lỗi khi chia văn bản: {e}")
        return []

def query_collection(vectorstore, prompt, n_results=10):
    try:
        results = vectorstore.similarity_search_with_score(prompt, k=n_results)
        if not results:
            return []
        docs_with_meta = [(doc.page_content, doc.metadata) for doc, _ in results]
        latest_doc, latest_meta = max(docs_with_meta, key=lambda x: x[1].get("uploaded_at", 0))
        return [latest_doc]
    except Exception as e:
        logging.error(f"Lỗi khi truy xuất vector store: {e}")
        st.error(f"Lỗi khi truy xuất vector store: {e}")
        return []

def re_rank_cross_encoders(prompt, documents, top_k=3):
    if not documents:
        return "", []
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)
        ranks = encoder_model.rank(prompt, documents, top_k=top_k)
        relevant_text = ""
        relevant_ids = []
        for rank in ranks:
            relevant_text += documents[rank["corpus_id"]] + "\n"
            relevant_ids.append(rank["corpus_id"])
        logging.info(f"Re-ranked with scores: {ranks} on {device}")
        return relevant_text, relevant_ids
    except Exception as e:
        logging.error(f"Lỗi khi re-ranking: {e}")
        st.error(f"Lỗi khi re-ranking: {e}")
        return "", []

# System prompt
system_prompt = """
You are an AI assistant tasked with providing detailed answers based solely on the given context.
"""

# ========== Hàm streaming với fallback ==========
@retry(stop_max_attempt_number=3, wait_fixed=2000)
def stream_response(user_question, relevant_text):
    try:
        client = Client(host=OLLAMA_BASE_URL)
        has_response = False
        full_response = ""

        for chunk in client.chat(
            model="gpt-oss:20b",
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context: {relevant_text}, Question: {user_question}"},
            ],
        ):
            if not chunk.get("done", False):
                has_response = True
                content = chunk["message"]["content"]
                full_response += content
                yield content

        if not has_response or full_response.strip().lower() in ["i don't know", "idk"]:
            st.warning("⚠️ Ollama không trả lời hoặc không có dữ liệu, chuyển sang OpenAI...")
            fallback_answer = query_openai_fallback(user_question)
            yield f"\n\n**OpenAI trả lời:** {fallback_answer}"

    except Exception as e:
        logging.error(f"Lỗi khi streaming response từ Ollama: {e}")
        st.warning("⚠️ Ollama bị lỗi, chuyển sang OpenAI...")
        fallback_answer = query_openai_fallback(user_question)
        yield f"\n\n**OpenAI trả lời:** {fallback_answer}"

# ========== Hàm chính xử lý câu hỏi ==========
def handle_userinput(user_question):
    """Xử lý input từ người dùng, stream câu trả lời và lưu lịch sử chat."""
    if not st.session_state.vectorstore:
        st.error("Vector store chưa được khởi tạo. Vui lòng kiểm tra DATA_FOLDER hoặc upload file.")
        return

    try:
        # 1. Kiểm tra server Ollama
        if not check_ollama_server():
            st.error(f"Không thể kết nối tới Ollama server tại {OLLAMA_BASE_URL}.")
            return

        # 2. Kiểm tra model
        if not check_ollama_model("gpt-oss:20b"):
            st.error("Mô hình gpt-oss:20b không tồn tại. Vui lòng chạy 'ollama pull gpt-oss:20b'.")
            return

        # 3. Lấy tài liệu từ vectorstore
        vectorstore = st.session_state.vectorstore
        documents = query_collection(vectorstore, user_question)
        relevant_text, relevant_ids = re_rank_cross_encoders(user_question, documents)

        # 4. Stream câu trả lời từ model
        placeholder = st.empty()
        full_answer = ""

        for token in stream_response(user_question, relevant_text):
            full_answer += token
            placeholder.markdown(full_answer)  # nội dung được update liên tục

        # 5. Lưu vào lịch sử chat (append, không ghi đè)
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        st.session_state.chat_history.append({"role": "bot", "content": full_answer})

        # 6. Hiển thị lịch sử chat đầy đủ
        st.write("---")
        st.write("### 🗂️ Lịch sử hội thoại")
        for chat in st.session_state.chat_history:
            if chat["role"] == "user":
                st.write(user_template.replace("{{MSG}}", chat["content"]), unsafe_allow_html=True)
            else:
                st.write(bot_template.replace("{{MSG}}", chat["content"]), unsafe_allow_html=True)

        # 7. Hiển thị tài liệu tái xếp hạng
        with st.expander("Xem tài liệu truy xuất "):
            st.write(relevant_text)
            logging.info(f"Relevant IDs: {relevant_ids}")

    except Exception as e:
        logging.error(f"Lỗi khi xử lý câu hỏi: {e}")
        st.error(f"Lỗi khi xử lý câu hỏi: {e}")

# ========== Main Streamlit App ==========
def main():
    st.set_page_config(page_title="CHAT BOX 2025", page_icon=":books:")
    st.markdown(css, unsafe_allow_html=True)
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # giữ toàn bộ hội thoại trong session
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    st.header("Tôi có thể hỗ trợ gì cho bạn? :books:")

    user_question = st.text_input("Nhập câu hỏi về dữ liệu của bạn:")
    if user_question:
        handle_userinput(user_question)

    # Xử lý file từ DATA_FOLDER
    if st.session_state.vectorstore is None:
        if not os.path.exists(DATA_FOLDER):
            st.warning(f"Thư mục {DATA_FOLDER} không tồn tại. Vui lòng tạo thư mục hoặc upload file.")
            logging.warning(f"Thư mục {DATA_FOLDER} không tồn tại.")
        else:
            with st.spinner("Đang xử lý file từ thư mục nguồn..."):
                files = get_all_files(DATA_FOLDER)
                if not files:
                    st.warning(f"Không tìm thấy file hợp lệ trong {DATA_FOLDER}.")
                for file_path in files:
                    file_name = os.path.basename(file_path)
                    text = extract_text_from_file(file_path=file_path)
                    if text:
                        text_chunks = get_text_chunks(text)
                        if text_chunks:
                            ollama_ef = OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model="bge-m3:latest")
                            if st.session_state.vectorstore is None:
                                st.session_state.vectorstore = Chroma.from_texts(
                                    texts=text_chunks,
                                    embedding=ollama_ef,
                                    persist_directory=CHROMA_DB_PATH,
                                    metadatas=[{"source": file_name}] * len(text_chunks),
                                    ids=[f"{file_name}_{i}" for i in range(len(text_chunks))],
                                )
                            else:
                                st.session_state.vectorstore.add_texts(
                                    texts=text_chunks,
                                    metadatas=[{"source": file_name}] * len(text_chunks),
                                    ids=[f"{file_name}_{i}" for i in range(len(text_chunks))]
                                )
                            logging.info(f"Đã xử lý file từ thư mục: {file_path}")
                        else:
                            logging.warning(f"Không thể chia văn bản từ file {file_name}")
                    else:
                        logging.warning(f"Không trích xuất văn bản từ file {file_name}")

    # Sidebar upload file
    with st.sidebar:
        st.subheader("Xử lý dữ liệu từ folder")
        st.write(f"Folder nguồn: **{DATA_FOLDER}**")

        st.subheader("Upload file trực tiếp")
        uploaded_files = st.file_uploader("Upload file (.pdf, .docx, .xlsx, .txt)", accept_multiple_files=True)
        if uploaded_files:
            for uploaded_file in uploaded_files:
                text = extract_text_from_file(uploaded_file=uploaded_file)
                if text:
                    text_chunks = get_text_chunks(text)
                    if text_chunks:
                        ollama_ef = OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model="nomic-embed-text:v1.5")
                        if st.session_state.vectorstore is None:
                            st.session_state.vectorstore = Chroma.from_texts(
                                texts=text_chunks,
                                embedding=ollama_ef,
                                persist_directory=CHROMA_DB_PATH,
                                metadatas=[{"source": uploaded_file.name}] * len(text_chunks),
                                ids=[f"{uploaded_file.name}_{i}" for i in range(len(text_chunks))],
                            )
                        else:
                            st.session_state.vectorstore.add_texts(
                                texts=text_chunks,
                                metadatas=[{"source": uploaded_file.name}] * len(text_chunks),
                                ids=[f"{uploaded_file.name}_{i}" for i in range(len(text_chunks))]
                            )
                        st.success(f"Đã xử lý file {uploaded_file.name} với chunking thông minh!")
                    else:
                        st.warning(f"Không thể chia văn bản từ file {uploaded_file.name}")
                else:
                    st.warning(f"Không thể trích xuất từ file {uploaded_file.name}")

if __name__ == '__main__':
    main()
