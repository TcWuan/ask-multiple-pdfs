import os
import logging
import tempfile
import hashlib
import gc
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
import torch
import pandas as pd
import streamlit as st
from docx import Document
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from sentence_transformers import CrossEncoder
from ollama import Client
import requests
from retrying import retry
from openai import OpenAI

from htmlTemplates import css, bot_template, user_template

# ========== Logging ==========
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

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY chưa được thiết lập trong file .env")

openai_client = OpenAI(api_key=OPENAI_API_KEY)

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "E://chroma_db")
DATA_FOLDER = os.getenv("DATA_FOLDER", "E://data")

OLLAMA_BASE_URL = "http://10.197.11.5:11434"
EXPECTED_DIMENSION = 768

# ========== Kiểm tra GPU ==========
logging.info(f"PyTorch CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    logging.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    logging.warning("No GPU detected, fallback to CPU.")

# ========== Hàm kiểm tra Ollama ==========
@retry(stop_max_attempt_number=3, wait_fixed=2000)
def check_ollama_server():
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}", timeout=5)
        if response.status_code == 200:
            logging.info("Kết nối tới Ollama server thành công.")
            return True
        logging.error(f"Không thể kết nối Ollama: HTTP {response.status_code}")
        return False
    except Exception as e:
        logging.error(f"Lỗi kết nối tới Ollama: {e}")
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
            logging.info(f"Mô hình {model_name} sẵn sàng.")
            return True
        logging.error(f"Mô hình {model_name} không tồn tại, cần pull trước.")
        return False
    except Exception as e:
        logging.error(f"Lỗi kiểm tra model {model_name}: {e}")
        raise

# ========== Fallback OpenAI ==========
def query_openai_fallback(user_question):
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Bạn là trợ lý AI thông minh, trả lời chính xác và chi tiết."},
                {"role": "user", "content": user_question},
            ],
            temperature=0.7,
        )
        return response.choices[0].message["content"]
    except Exception as e:
        logging.error(f"OpenAI fallback error: {e}")
        return "Xin lỗi, hiện tại không thể trả lời câu hỏi này."

# ========== Xử lý dữ liệu ==========
def get_all_files(folder_path):
    try:
        return [
            os.path.join(folder_path, f)
            for f in os.listdir(folder_path)
            if f.lower().endswith((".pdf", ".docx", ".xlsx", ".txt"))
        ]
    except Exception as e:
        logging.error(f"Lỗi đọc thư mục {folder_path}: {e}")
        return []

def extract_text_from_file(file_path=None, uploaded_file=None):
    """Trích xuất văn bản từ nhiều định dạng file."""
    file_name = file_path or (uploaded_file.name if uploaded_file else "unknown")
    try:
        if file_path and file_path.lower().endswith(".pdf"):
            loader = PyMuPDFLoader(file_path)
            docs = loader.load()
            return "\n".join([doc.page_content for doc in docs])
        elif uploaded_file and uploaded_file.name.lower().endswith(".pdf"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.read())
                loader = PyMuPDFLoader(temp_file.name)
                docs = loader.load()
            os.unlink(temp_file.name)
            return "\n".join([doc.page_content for doc in docs])

        elif file_path and file_path.lower().endswith(".docx"):
            doc = Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs])

        elif uploaded_file and uploaded_file.name.lower().endswith(".docx"):
            doc = Document(uploaded_file)
            return "\n".join([para.text for para in doc.paragraphs])

        elif file_path and file_path.lower().endswith(".xlsx"):
            df = pd.read_excel(file_path)
            return df.to_string()

        elif uploaded_file and uploaded_file.name.lower().endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)
            return df.to_string()

        elif file_path and file_path.lower().endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        elif uploaded_file and uploaded_file.name.lower().endswith(".txt"):
            return uploaded_file.read().decode("utf-8")

        logging.warning(f"Định dạng file không hỗ trợ: {file_name}")
        return ""
    except Exception as e:
        logging.error(f"Lỗi khi trích xuất file {file_name}: {e}")
        return ""

def get_text_chunks(text):
    """Chia văn bản thành các chunk nhỏ để indexing."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""],
    )
    return splitter.split_text(text)

# ========== CrossEncoder tối ưu ==========
def init_cross_encoder():
    """Khởi tạo CrossEncoder chỉ 1 lần, dùng float16 nếu có GPU."""
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cuda" if torch.cuda.is_available() else "cpu",
        model_kwargs={"torch_dtype": dtype}  # ✅ Đúng
    )

def re_rank_cross_encoders(prompt, documents, top_k=3):
    if not documents:
        return "", []
    try:
        encoder = st.session_state.cross_encoder_model
        ranks = encoder.rank(prompt, documents, top_k=top_k)
        relevant_text = "\n".join([documents[r["corpus_id"]] for r in ranks])
        relevant_ids = [r["corpus_id"] for r in ranks]
        logging.info(f"Re-ranked {len(documents)} docs with scores: {ranks}")
        return relevant_text, relevant_ids
    except Exception as e:
        logging.error(f"Lỗi re-ranking: {e}")
        return "", []

# ========== Ollama Streaming ==========
system_prompt = "You are an AI assistant tasked with providing detailed answers based solely on the given context."

def stream_response(user_question, relevant_text, stream_output=True):
    try:
        client = Client(host=OLLAMA_BASE_URL)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context: {relevant_text}\nQuestion: {user_question}"}
        ]

        if not stream_output:
            response = client.chat(model="gpt-oss:20b", messages=messages)
            return [response["message"]["content"]]

        for chunk in client.chat(model="gpt-oss:20b", stream=True, messages=messages):
            if not chunk.get("done", False):
                yield chunk["message"]["content"]

    except Exception as e:
        logging.error(f"Lỗi streaming từ Ollama: {e}")
        yield f"\n\n⚠️ Ollama bị lỗi, fallback sang OpenAI...\n{query_openai_fallback(user_question)}"

# ========== Truy vấn VectorStore ==========
def query_collection(vectorstore, prompt, n_results=10):
    try:
        results = vectorstore.similarity_search_with_score(prompt, k=n_results)
        if not results:
            return []
        docs = [doc.page_content for doc, _ in results]
        return docs
    except Exception as e:
        logging.error(f"Lỗi query vectorstore: {e}")
        return []

# ========== Xử lý câu hỏi ==========
def handle_userinput(user_question):
    if not st.session_state.vectorstore:
        st.error("Vector store chưa được khởi tạo. Hãy upload hoặc thêm dữ liệu trước.")
        return

    if not check_ollama_server():
        st.error(f"Không thể kết nối tới Ollama tại {OLLAMA_BASE_URL}")
        return

    if not check_ollama_model("gpt-oss:20b"):
        st.error("Model gpt-oss:20b chưa có sẵn, hãy pull trước.")
        return

    # 1. Lấy tài liệu từ VectorStore
    documents = query_collection(st.session_state.vectorstore, user_question)
    relevant_text, relevant_ids = re_rank_cross_encoders(user_question, documents)

    # 2. Streaming từ model
    placeholder = st.empty()
    full_answer = ""
    for token in stream_response(user_question, relevant_text):
        full_answer += token
        placeholder.markdown(full_answer)

    # 3. Lưu vào lịch sử
    st.session_state.chat_history.append({"role": "user", "content": user_question})
    st.session_state.chat_history.append({"role": "bot", "content": full_answer})

    # 4. Hiển thị lịch sử
    st.write("---")
    for chat in st.session_state.chat_history:
        template = user_template if chat["role"] == "user" else bot_template
        st.write(template.replace("{{MSG}}", chat["content"]), unsafe_allow_html=True)

    with st.expander("Xem tài liệu liên quan"):
        st.write(relevant_text)

    torch.cuda.empty_cache()
    gc.collect()

# ========== Xử lý file song song ==========
def process_file(file_path):
    text = extract_text_from_file(file_path=file_path)
    return get_text_chunks(text) if text else []

def build_vectorstore_from_folder():
    files = get_all_files(DATA_FOLDER)
    if not files:
        st.warning(f"Không tìm thấy file hợp lệ trong {DATA_FOLDER}.")
        return None

    if os.path.exists(CHROMA_DB_PATH):
        return Chroma(
    persist_directory=CHROMA_DB_PATH,
    embedding_function=st.session_state.ollama_embeddings  # ✅ Sử dụng embedding_function thay vì embedding
)

    with ThreadPoolExecutor(max_workers=4) as executor:
        all_chunks = [chunk for chunks in executor.map(process_file, files) for chunk in chunks]

    if all_chunks:
        return Chroma.from_texts(
            texts=all_chunks,
            embedding=st.session_state.ollama_embeddings,
            persist_directory=CHROMA_DB_PATH
        )
    return None

# ========== Main App ==========
def main():
    st.set_page_config(page_title="CHAT BOX 2025", page_icon=":books:", layout="wide")
    st.markdown(css, unsafe_allow_html=True)

    # Init session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "cross_encoder_model" not in st.session_state:
        st.session_state.cross_encoder_model = init_cross_encoder()
    if "ollama_embeddings" not in st.session_state:
        st.session_state.ollama_embeddings = OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model="nomic-embed-text:v1.5")

    st.header("Tôi có thể hỗ trợ gì cho bạn? :books:")

    # Xây dựng vectorstore nếu chưa có
    if st.session_state.vectorstore is None:
        with st.spinner("Đang xây dựng vector store..."):
            st.session_state.vectorstore = build_vectorstore_from_folder()

    # User input
    user_question = st.text_input("Nhập câu hỏi:")
    if user_question:
        handle_userinput(user_question)

    # Sidebar upload file
    with st.sidebar:
        st.subheader("Upload file mới")
        uploaded_files = st.file_uploader("Upload file (.pdf, .docx, .xlsx, .txt)", accept_multiple_files=True)
        if uploaded_files:
            for uploaded_file in uploaded_files:
                text = extract_text_from_file(uploaded_file=uploaded_file)
                if text:
                    chunks = get_text_chunks(text)
                    st.session_state.vectorstore.add_texts(chunks)
                    st.success(f"Đã thêm file {uploaded_file.name} vào vector store!")

if __name__ == "__main__":
    main()
