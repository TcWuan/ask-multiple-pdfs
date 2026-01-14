# data_processing.py
import os
import glob
import logging
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from docx import Document
import pandas as pd

# Cấu hình logging (nếu chưa có)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Đường dẫn để lưu trữ Chroma vectorstore
CHROMA_DB_PATH = "E://chroma_db"

# Đường dẫn folder chứa dữ liệu
DATA_FOLDER = "E://data"

# Đọc tất cả file hợp lệ trong folder
def get_all_files(folder_path):
    files = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf") or filename.endswith(".docx") or filename.endswith(".xlsx"):
            files.append(os.path.join(folder_path, filename))
    return files

# Trích xuất nội dung từ từng loại file
def extract_text_from_file(uploaded_file):
    try:
        if uploaded_file.name.endswith(".pdf"):
            text = ""
            pdf_reader = PdfReader(uploaded_file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
            return text
        elif uploaded_file.name.endswith(".docx"):
            doc = Document(uploaded_file)
            return "\n".join([para.text for para in doc.paragraphs])
        elif uploaded_file.name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)
            return df.to_string()
        elif uploaded_file.name.endswith(".txt"):
            return uploaded_file.read().decode("utf-8")
        else:
            return ""
    except Exception as e:
        logging.error(f"Lỗi khi trích xuất text từ file {uploaded_file.name}: {e}")
        return ""

def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Tạo hoặc load Chroma vectorstore
    if os.path.exists(CHROMA_DB_PATH):
        # Load từ thư mục nếu đã tồn tại
        try:
            vectorstore = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
            # Thêm dữ liệu mới vào Chroma (nếu có)
            if text_chunks:
                vectorstore.add_texts(texts=text_chunks)
        except Exception as e:
            logging.error(f"Lỗi khi load hoặc thêm dữ liệu vào Chroma DB từ {CHROMA_DB_PATH}: {e}")
            return None
    else:
        # Tạo mới và lưu trữ
        try:
            vectorstore = Chroma.from_texts(texts=text_chunks, embedding=embeddings, persist_directory=CHROMA_DB_PATH)
            vectorstore.persist()
        except Exception as e:
            logging.error(f"Lỗi khi tạo và lưu Chroma DB vào {CHROMA_DB_PATH}: {e}")
            return None

    return vectorstore

def process_data_folder():
    """Xử lý dữ liệu từ thư mục DATA_FOLDER và lưu vào Chroma."""
    all_files = get_all_files(DATA_FOLDER)
    all_texts = []
    for file_path in all_files:
        try:
            with open(file_path, 'rb') as f:  # Mở file ở chế độ binary
                class MockUploadedFile:
                    def __init__(self, file_path):
                        self.name = os.path.basename(file_path)
                uploaded_file = MockUploadedFile(file_path)
                text = extract_text_from_file(uploaded_file)
                if text:
                    all_texts.append(text)
                else:
                    logging.warning(f"Không thể trích xuất nội dung từ file {file_path}.")
        except Exception as e:
            logging.error(f"Lỗi khi đọc file {file_path}: {e}")

    if all_texts:
        text_chunks = get_text_chunks("\n".join(all_texts))
        vectorstore = get_vectorstore(text_chunks)
        if vectorstore:
            logging.info("Đã xử lý dữ liệu từ thư mục và cập nhật Chroma thành công.")
            return vectorstore
        else:
            logging.error("Không thể tạo hoặc cập nhật vectorstore.")
            return None
    else:
        logging.info("Không có file nào để xử lý trong thư mục.")
        return None