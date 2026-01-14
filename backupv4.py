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
import ollama
import requests
from retrying import retry
import torch
import time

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
        logging.StreamHandler()  # bỏ dòng này nếu chỉ muốn log vào file
    ]
)

# ========== Load biến môi trường ==========
load_dotenv()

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
    """Kiểm tra kết nối tới Ollama server với retry."""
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
    """Kiểm tra xem mô hình có tồn tại trên Ollama server không với retry."""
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

# ========== Hàm kiểm tra file trùng ==========
def get_file_hash(file_path):
    """Tính hash của file để kiểm tra thay đổi nội dung."""
    try:
        hasher = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception as e:
        logging.error(f"Lỗi khi tính hash file {file_path}: {e}")
        return None

def check_file_in_chroma(vectorstore, file_name):
    """Kiểm tra xem file đã được thêm vào Chroma DB chưa."""
    try:
        results = vectorstore.get(where={"source": file_name})
        return bool(results['ids'])
    except Exception as e:
        logging.error(f"Lỗi khi kiểm tra file {file_name} trong Chroma DB: {e}")
        return False

# ========== Các hàm xử lý dữ liệu ==========
def get_all_files(folder_path):
    """Đọc tất cả file hợp lệ trong folder."""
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
    """Trích xuất nội dung từ nhiều loại file."""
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
    """Chia văn bản thành các đoạn nhỏ thông minh."""
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ".", "?", "!", " ", ""],
        )
        chunks = text_splitter.split_text(text)
        return chunks
    except Exception as e:
        logging.error(f"Lỗi khi chia văn bản: {e}")
        st.error(f"Lỗi khi chia văn bản: {e}")
        return []

def get_vectorstore(text_chunks, file_name, vectorstore=None):
    """Tạo hoặc cập nhật Chroma vectorstore với Ollama embeddings."""
    model_name = "nomic-embed-text:v1.5"
    try:
        if not check_ollama_server():
            raise ValueError(f"Không thể kết nối tới Ollama server tại {OLLAMA_BASE_URL}. Vui lòng kiểm tra server.")
        if not check_ollama_model(model_name):
            raise ValueError(f"Mô hình {model_name} không tồn tại. Chạy 'ollama pull {model_name}'.")

        ollama_ef = OllamaEmbeddings(
            base_url=OLLAMA_BASE_URL,
            model=model_name,
        )
        
        if vectorstore is None and os.path.exists(CHROMA_DB_PATH):
            vectorstore = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=ollama_ef)
        
        if vectorstore and check_file_in_chroma(vectorstore, file_name):
            logging.info(f"File {file_name} đã tồn tại trong Chroma DB, bỏ qua.")
            return vectorstore
        
        if text_chunks:
            if vectorstore:
                old_ids = vectorstore.get(where={"source": file_name})['ids']
                if old_ids:
                    vectorstore.delete(ids=old_ids)
                    logging.info(f"Đã xóa các chunk cũ của file {file_name}.")
                
                ids = [f"{file_name}_{i}" for i in range(len(text_chunks))]
                timestamp = time.time()
                metas = [{"source": file_name, "uploaded_at": timestamp} for _ in text_chunks]
                vectorstore.add_texts(texts=text_chunks, metadatas=metas, ids=ids)
            else:
                vectorstore = Chroma.from_texts(
                    texts=text_chunks,
                    embedding=ollama_ef,
                    persist_directory=CHROMA_DB_PATH,
                    metadatas=[{"source": file_name}]*len(text_chunks),
                    ids=[f"{file_name}_{i}" for i in range(len(text_chunks))],
                )
        return vectorstore
    except Exception as e:
        if "InvalidArgumentError" in str(e) and "dimension" in str(e).lower():
            logging.error(f"Kích thước vector không khớp: {e}. Xóa thư mục {CHROMA_DB_PATH} và thử lại.")
            st.error(f"Kích thước vector không khớp. Vui lòng xóa thư mục {CHROMA_DB_PATH} và chạy lại.")
            raise
        else:
            logging.error(f"Lỗi khi tạo Chroma vectorstore: {e}")
            st.error(f"Lỗi khi tạo Chroma vectorstore: {e}")
            raise

def query_collection(vectorstore, prompt, n_results=10):
    """Truy xuất từ vector store."""
    try:
        results = vectorstore.similarity_search_with_score(prompt, k=n_results)
        if not results:
            results = []
        #lấy doc + metadata    
        docs_with_meta = [(doc.page_content, doc.metadata) for doc, _ in results]

        #lọc cái có uploaded_at mới nhất
        latest_doc, latest_meta = max(
            docs_with_meta

            , key=lambda x: x[1].get("uploaded_at", 0)
        )  
        # trả về 1 document mới nhất 
        return [latest_doc] 
    except Exception as e:
        logging.error(f"Lỗi khi truy xuất vector store: {e}")
        st.error(f"Lỗi khi truy xuất vector store: {e}")
        return []

def re_rank_cross_encoders(prompt, documents, top_k=3):
    """Re-ranking với cross-encoder, dùng GPU nếu có."""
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

def get_conversation_chain(vectorstore):
    """Tạo chain hội thoại với Ollama."""
    try:
        llm = Ollama(
            model="gpt-oss:20b",
            base_url=OLLAMA_BASE_URL,
        )
        memory = ConversationBufferMemory(
            memory_key='chat_history',
            return_messages=True
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
        conversation_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            memory=memory
        )
        return conversation_chain
    except Exception as e:
        logging.error(f"Lỗi khi tạo conversation chain: {e}")
        st.error(f"Lỗi khi tạo conversation chain: {e}")
        return None

# System prompt
system_prompt = """
You are an AI assistant tasked with providing detailed answers based solely on the given context. Your goal is to analyze the information provided and formulate a comprehensive, well-structured response to the question.

context will be passed as "Context:"
user question will be passed as "Question:"

To answer the question:
1. Thoroughly analyze the context, identifying key information relevant to the question.
2. Organize your thoughts and plan your response to ensure a logical flow of information.
3. Formulate a detailed answer that directly addresses the question, using only the information provided in the context.
4. Ensure your answer is comprehensive, covering all relevant aspects found in the context.
5. If the context doesn't contain sufficient information to fully answer the question, state this clearly in your response.

Format your response as follows:
1. Use clear, concise language.
2. Organize your answer into paragraphs for readability.
3. Use bullet points or numbered lists where appropriate to break down complex information.
4. If relevant, include any headings or subheadings to structure your response.
5. Ensure proper grammar, punctuation, and spelling throughout your answer.

Important: Base your entire response solely on the information provided in the context. Do not include any external knowledge or assumptions not present in the given text.
"""

def handle_userinput(user_question):
    """Hiển thị hội thoại với streaming."""
    if not st.session_state.vectorstore:
        st.error("Vector store chưa được khởi tạo. Vui lòng kiểm tra DATA_FOLDER hoặc upload file.")
        return

    try:
        if not check_ollama_server():
            st.error(f"Không thể kết nối tới Ollama server tại {OLLAMA_BASE_URL}. Vui lòng kiểm tra server.")
            return

        if not check_ollama_model("gpt-oss:20b"):
            st.error("Mô hình gpt-oss:20b không tồn tại. Vui lòng chạy 'ollama pull gpt-oss:20b'.")
            return

        vectorstore = st.session_state.vectorstore
        documents = query_collection(vectorstore, user_question)
        relevant_text, relevant_ids = re_rank_cross_encoders(user_question, documents)

        @retry(stop_max_attempt_number=3, wait_fixed=2000)
        def invoke_conversation():
            try:
                return st.session_state.conversation.invoke({'question': user_question})
            except Exception as e:
                logging.error(f"Lỗi khi gọi conversation chain: {e}")
                raise

        # gọi chain để lưu vào lịch sử chat
        response = invoke_conversation()
        st.session_state.chat_history = response['chat_history']

        # streaming response từ Ollama server
        from ollama import Client

        @retry(stop_max_attempt_number=3, wait_fixed=2000)
        def stream_response():
            try:
                client = Client(host="http://10.197.11.5:11435")
                for chunk in client.chat(
                    model="gpt-oss:20b",
                    stream=True,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Context: {relevant_text}, Question: {user_question}"},
                    ],
                ):
                    if not chunk.get("done", False):
                        yield chunk["message"]["content"]
            except Exception as e:
                logging.error(f"Lỗi khi streaming response: {e}")
                st.error(f"Lỗi khi streaming response: {e}")
                return

        # hiển thị stream ra màn hình
        st.write_stream(stream_response())

        # hiển thị lịch sử chat
        chat = st.session_state.chat_history
        for i in range(len(chat) - 1, 0, -2):
            st.write(bot_template.replace("{{MSG}}", chat[i].content), unsafe_allow_html=True)
            st.write(user_template.replace("{{MSG}}", chat[i-1].content), unsafe_allow_html=True)

        # hiển thị info tái xếp hạng
        with st.expander("Xem tài liệu truy xuất và re-rank"):
            # chỉ hiển thị text cho dễ đọc
            st.write(relevant_text)
            # log IDs thay vì show ra màn hình
            logging.info(f"Relevant IDs: {relevant_ids}")

    except Exception as e:
        logging.error(f"Lỗi khi xử lý câu hỏi: {e}")
        st.error(f"Lỗi khi xử lý câu hỏi: {e}")
        
def handle_userinput(user_question):
    """Hiển thị hội thoại với streaming."""
    if not st.session_state.vectorstore:
        st.error("Vector store chưa được khởi tạo. Vui lòng kiểm tra DATA_FOLDER hoặc upload file.")
        return
    
    try:
        if not check_ollama_server():
            st.error(f"Không thể kết nối tới Ollama server tại {OLLAMA_BASE_URL}. Vui lòng kiểm tra server.")
            return
        
        if not check_ollama_model("gpt-oss:20b"):
            st.error("Mô hình gpt-oss:20b không tồn tại. Vui lòng chạy 'ollama pull gpt-oss:20b'.")
            return

        vectorstore = st.session_state.vectorstore
        documents = query_collection(vectorstore, user_question)
        relevant_text, relevant_ids = re_rank_cross_encoders(user_question, documents)
        
        @retry(stop_max_attempt_number=3, wait_fixed=2000)
        def invoke_conversation():
            try:
                return st.session_state.conversation.invoke({'question': user_question})
            except Exception as e:
                logging.error(f"Lỗi khi gọi conversation chain: {e}")
                raise

        # gọi chain để lưu vào lịch sử chat
        response = invoke_conversation()
        st.session_state.chat_history = response['chat_history']
        
        # streaming response từ Ollama server
        from ollama import Client

        @retry(stop_max_attempt_number=3, wait_fixed=2000)
        def stream_response():
            try:
                client = Client(host="http://10.197.11.5:11435")
                for chunk in client.chat(
                    model="gpt-oss:20b",
                    stream=True,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Context: {relevant_text}, Question: {user_question}"},
                    ],
                ):
                    if not chunk.get("done", False):
                        yield chunk["message"]["content"]
            except Exception as e:
                logging.error(f"Lỗi khi streaming response: {e}")
                st.error(f"Lỗi khi streaming response: {e}")
                return

        # hiển thị stream ra màn hình
        st.write_stream(stream_response())

        # hiển thị lịch sử chat
        chat = st.session_state.chat_history
        for i in range(len(chat) - 1, 0, -2):
            st.write(bot_template.replace("{{MSG}}", chat[i].content), unsafe_allow_html=True)
            st.write(user_template.replace("{{MSG}}", chat[i-1].content), unsafe_allow_html=True)
        
        # hiển thị info tái xếp hạng
        with st.expander("Xem tài liệu truy xuất và re-rank"):
            st.write(relevant_ids)
            st.write(relevant_text)

    except Exception as e:
        logging.error(f"Lỗi khi xử lý câu hỏi: {e}")
        st.error(f"Lỗi khi xử lý câu hỏi: {e}")

# ========== Main Streamlit App ==========
def main():
    st.set_page_config(page_title="CHAT BOX NÂNG CẤP 2025", page_icon=":books:")
    st.markdown(css, unsafe_allow_html=True)

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    st.header("Tôi có thể hỗ trợ gì cho bạn? :books:")

    user_question = st.text_input("Nhập câu hỏi về dữ liệu của bạn:")
    if user_question and st.session_state.conversation:
        handle_userinput(user_question)

    def create_conversation_chain(new_text_chunks=None, file_name=None):
        with st.spinner("Đang xử lý dữ liệu với GPU nếu có..."):
            try:
                if new_text_chunks and file_name:
                    st.session_state.vectorstore = get_vectorstore(new_text_chunks, file_name, st.session_state.vectorstore)
                if st.session_state.vectorstore:
                    st.session_state.conversation = get_conversation_chain(st.session_state.vectorstore)
                else:
                    st.error("Không thể tạo vectorstore. Vui lòng kiểm tra DATA_FOLDER hoặc upload file.")
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Lỗi không xác định khi tạo vectorstore: {e}")
                logging.error(f"Lỗi khi tạo conversation chain: {e}")

    # Xử lý file từ DATA_FOLDER
    if st.session_state.vectorstore is None:
        if not os.path.exists(DATA_FOLDER):
            st.warning(f"Thư mục {DATA_FOLDER} không tồn tại. Vui lòng tạo thư mục hoặc upload file.")
            logging.warning(f"Thư mục {DATA_FOLDER} không tồn tại.")
        else:
            with st.spinner("Đang xử lý file từ thư mục nguồn..."):
                files = get_all_files(DATA_FOLDER)
                if not files:
                    st.warning(f"Không tìm thấy file hợp lệ trong {DATA_FOLDER}. Vui lòng thêm file PDF/DOCX/XLSX/TXT.")
                for file_path in files:
                    file_name = os.path.basename(file_path)
                    text = extract_text_from_file(file_path=file_path)
                    if text:
                        text_chunks = get_text_chunks(text)
                        if text_chunks:
                            create_conversation_chain(text_chunks, file_name)
                            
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
                        create_conversation_chain(text_chunks, uploaded_file.name)
                        st.success(f"Đã xử lý file {uploaded_file.name} với chunking thông minh!")
                    else:
                        st.warning(f"Không thể chia văn bản từ file {uploaded_file.name}")
                else:
                    st.warning(f"Không thể trích xuất từ file {uploaded_file.name}")

if __name__ == '__main__':
    main()