# -*- coding: utf-8 -*-
import os
import requests
import logging
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from ollama import Client
from openai import OpenAI
from retrying import retry

# =========================
#  Cấu hình trực tiếp
# =========================
OPENAI_API_KEY = "sk-xxxxxx"  # <-- Thay API Key OpenAI của bạn
ZABBIX_URL = "http://10.198.1.156/api_jsonrpc.php"
ZABBIX_API_TOKEN = "b72d3bc16779810fbd8966a2cb6d848b9f68449a2f75476b2d1340c74688eaa7"

OLLAMA_BASE_URL = "http://10.197.11.5:11434"
#OLLAMA_BASE_URL = "http://172.0.0.1:11434"
CHROMA_DB_PATH = "E:\\zabbix_chroma_db"  # <-- Đảm bảo thư mục tồn tại

# =========================
#  Logging
# =========================
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# =========================
#  Clients
# =========================
if not OPENAI_API_KEY:
    raise ValueError("⚠️ OPENAI_API_KEY chưa được cấu hình trong code")
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# =========================
#  Zabbix API với API Token
# =========================
def zabbix_login():
    """Trả về API Token để tái sử dụng"""
    if not ZABBIX_API_TOKEN:
        raise ValueError("API token chưa được cấu hình!")
    return ZABBIX_API_TOKEN

def zabbix_headers(token):
    """Tạo headers chuẩn để gọi API với Bearer Token"""
    return {
        "Content-Type": "application/json-rpc",
        "Authorization": f"Bearer {token}"
    }

def get_hosts(token):
    """Lấy danh sách host từ Zabbix"""
    payload = {
        "jsonrpc": "2.0",
        "method": "host.get",
        "params": {
            "output": ["hostid", "host"],
            "selectInterfaces": ["ip"]
        },
        "id": 2
    }
    r = requests.post(ZABBIX_URL, json=payload, headers=zabbix_headers(token))
    logging.info(f"get_hosts status: {r.status_code}, response: {r.text}")
    r.raise_for_status()

    result = r.json()
    if "error" in result:
        raise Exception(f"Zabbix API error: {result['error']}")
    return result["result"]

def get_items_by_host(token, hostid):
    """Lấy item của 1 host"""
    payload = {
        "jsonrpc": "2.0",
        "method": "item.get",
        "params": {
            "hostids": hostid,
            "output": ["itemid", "name", "key_", "lastvalue"],
            "sortfield": "name"
        },
        "id": 3
    }
    r = requests.post(ZABBIX_URL, json=payload, headers=zabbix_headers(token))
    logging.info(f"get_items_by_host status: {r.status_code}, response: {r.text}")
    r.raise_for_status()

    result = r.json()
    if "error" in result:
        raise Exception(f"Zabbix API error: {result['error']}")
    return result["result"]

def get_alerts(token, hostid):
    """Lấy danh sách trigger/alert"""
    payload = {
        "jsonrpc": "2.0",
        "method": "trigger.get",
        "params": {
            "hostids": hostid,
            "output": ["triggerid", "description", "priority", "status"],
            "expandDescription": True,
            "only_true": False,
        },
        "id": 4
    }
    r = requests.post(ZABBIX_URL, json=payload, headers=zabbix_headers(token))
    logging.info(f"get_alerts status: {r.status_code}, response: {r.text}")
    r.raise_for_status()

    data = r.json()["result"]
    alerts = []
    for t in data:
        status = "Enabled" if t["status"] == "0" else "Disabled"
        alerts.append(f"{t['description']} (Priority: {t['priority']}, Status: {status})")

    return alerts

# =========================
#  Xử lý dữ liệu host
# =========================
def process_host_data(host_info, items):
    """Chuẩn hóa dữ liệu từ items, lấy tất cả network interface và tìm key động"""

    # ===== Helper function tìm theo pattern =====
    def get_value_contains(pattern_list):
        for i in items:
            for pattern in pattern_list:
                if pattern in i["key_"]:
                    try:
                        return float(i.get("lastvalue", 0))
                    except:
                        return 0
        return 0

    # ===== RAM =====
    ram_total = get_value_contains(["vm.memory.size[total]"]) / (1024 ** 3)
    # Ưu tiên 'used', nếu không có thì tính = total - available
    ram_used = get_value_contains(["vm.memory.size[used]"]) / (1024 ** 3)
    if ram_used == 0:
        ram_available = get_value_contains(["vm.memory.size[available]"]) / (1024 ** 3)
        if ram_total > 0 and ram_available > 0:
            ram_used = ram_total - ram_available

    # ===== Disk =====
    # Lấy partition root '/' nếu có, nếu không lấy partition đầu tiên
    disk_total = 0
    disk_used = 0
    for i in items:
        if i["key_"].startswith("vfs.fs.size[/,total]"):
            disk_total = float(i.get("lastvalue", 0)) / (1024 ** 3)
        elif i["key_"].startswith("vfs.fs.size[/,used]"):
            disk_used = float(i.get("lastvalue", 0)) / (1024 ** 3)

    # Nếu không có '/', lấy phân vùng đầu tiên trong danh sách
    if disk_total == 0 or disk_used == 0:
        for i in items:
            if "vfs.fs.size" in i["key_"] and ",total]" in i["key_"] and disk_total == 0:
                disk_total = float(i.get("lastvalue", 0)) / (1024 ** 3)
            elif "vfs.fs.size" in i["key_"] and ",used]" in i["key_"] and disk_used == 0:
                disk_used = float(i.get("lastvalue", 0)) / (1024 ** 3)

    # ===== Network interface =====
    interfaces = {}
    for i in items:
        key = i["key_"]
        if key.startswith("net.if.in[") or key.startswith("net.if.out["):
            iface_name = key[key.find("[") + 1:key.find("]")]
            if iface_name not in interfaces:
                interfaces[iface_name] = {"in": 0, "out": 0}
            if key.startswith("net.if.in["):
                interfaces[iface_name]["in"] = float(i.get("lastvalue", 0) or 0)
            elif key.startswith("net.if.out["):
                interfaces[iface_name]["out"] = float(i.get("lastvalue", 0) or 0)

    return {
        "hostname": host_info["host"],
        "ip": host_info["interfaces"][0]["ip"] if host_info.get("interfaces") else None,
        "cpu_usage": get_value_contains(["system.cpu.util"]),
        "ram_total": round(ram_total, 2),
        "ram_used": round(ram_used, 2),
        "ram_usage": round((ram_used / ram_total * 100), 2) if ram_total > 0 else 0,
        "disk_total": round(disk_total, 2),
        "disk_used": round(disk_used, 2),
        "disk_usage": round((disk_used / disk_total * 100), 2) if disk_total > 0 else 0,
        "interfaces": interfaces,
        "uptime": get_value_contains(["system.uptime"])
    }

def collect_zabbix_data():
    """Lấy đầy đủ dữ liệu từ Zabbix"""
    token = zabbix_login()
    hosts = get_hosts(token)
    logging.info(f"Số lượng host lấy được: {len(hosts)}")

    result = []
    for h in hosts:
        items = get_items_by_host(token, h["hostid"])
        host_data = process_host_data(h, items)
        host_data["alerts"] = get_alerts(token, h["hostid"])
        result.append(host_data)

    logging.debug(f"Chi tiết host: {result}")
    return result

# =========================
#  OpenAI Fallback
# =========================
def query_openai_fallback(user_question, context=""):
    """Dùng OpenAI khi Ollama fail"""
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Bạn là trợ lý AI, hãy trả lời dựa trên context."},
                {"role": "user", "content": f"Context: {context}\nQuestion: {user_question}"}
            ]
        )
        return response.choices[0].message.content
    except Exception as e:
        logging.error(f"OpenAI fallback error: {e}")
        return "Xin lỗi, hiện tại không thể trả lời."

# =========================
#  Ollama Streaming
# =========================
system_prompt = "Bạn là AI, hãy trả lời câu hỏi dựa trên context được cung cấp."

@retry(stop_max_attempt_number=3, wait_fixed=2000)
def stream_response(user_question, relevant_text):
    """Stream dữ liệu từ Ollama"""
    try:
        client = Client(host=OLLAMA_BASE_URL)
        full_response = ""
        for chunk in client.chat(
            model="gpt-oss:20b",
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context: {relevant_text}\nQuestion: {user_question}"}
            ],
        ):
            if not chunk.get("done", False):
                token = chunk["message"]["content"]
                full_response += token
                yield token
        if not full_response.strip():
            yield query_openai_fallback(user_question, relevant_text)
    except Exception as e:
        logging.error(f"Ollama stream error: {e}")
        yield query_openai_fallback(user_question, relevant_text)

# =========================
#  VectorStore
# =========================
def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=150,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""]
    )
    return splitter.split_text(text)

def index_hosts_into_vectorstore(hosts, vectorstore):
    """Đưa dữ liệu host vào VectorStore mà không xóa collection cũ"""
    texts = []
    for h in hosts:
        # Hiển thị tất cả network interface
        network_text = "\n".join([
            f"  - {iface}: In={data['in']} Mbps, Out={data['out']} Mbps"
            for iface, data in h.get("interfaces", {}).items()
        ]) if h.get("interfaces") else "None"

        text = (
            f"Host: {h['hostname']} (IP: {h['ip']})\n"
            f"CPU Usage: {h['cpu_usage']}%\n"
            f"RAM: {h['ram_used']}GB/{h['ram_total']}GB ({h['ram_usage']}%)\n"
            f"Disk: {h['disk_used']}GB/{h['disk_total']}GB ({h['disk_usage']}%)\n"
            f"Network Traffic:\n{network_text}\n"
            f"Uptime: {h['uptime']} seconds\n"
            f"Alerts: {', '.join(h['alerts']) if h['alerts'] else 'None'}"
        )
        texts.append(text)

    # ❌ Không xóa collection cũ nữa, chỉ thêm dữ liệu mới
    try:
        vectorstore.add_texts(
            texts=texts,
            metadatas=[{"source": "zabbix"}] * len(texts)
        )
        logging.info(f"✅ Đã thêm {len(texts)} host vào Chroma DB")
    except Exception as e:
        logging.error(f"❌ Lỗi khi thêm dữ liệu vào Chroma DB: {e}")
        raise

    # Lưu dữ liệu xuống disk
    try:
        vectorstore.persist()
        logging.info("💾 Đã lưu dữ liệu xuống disk thành công")
    except Exception as e:
        logging.error(f"❌ Lỗi khi persist dữ liệu xuống disk: {e}")
        raise

    return vectorstore

# =========================
#  Handle Q&A
# =========================
def handle_user_question(user_question):
    vectorstore = st.session_state.vectorstore
    if not vectorstore:
        st.error("⚠️ Chưa có dữ liệu trong VectorStore (hãy load dữ liệu từ Zabbix trước).")
        return

    results = vectorstore.similarity_search(user_question, k=50)
    context = "\n".join([doc.page_content for doc in results])

    placeholder = st.empty()
    full_answer = ""
    for token in stream_response(user_question, context):
        full_answer += token
        placeholder.markdown(full_answer)

    st.session_state.chat_history.append({"role": "user", "content": user_question})
    st.session_state.chat_history.append({"role": "bot", "content": full_answer})

    st.write("---")
    st.subheader("💬 Lịch sử hội thoại")
    for chat in st.session_state.chat_history:
        role = "👤 Bạn" if chat["role"] == "user" else "🤖 Bot"
        st.write(f"**{role}:** {chat['content']}")

# =========================
#  Main App
# =========================
def main():
    st.set_page_config(page_title="Zabbix ChatBot", page_icon="📡", layout="wide")
    st.title("📡 ChatBot + Zabbix API")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "vectorstore" not in st.session_state:
        embeddings = OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model="nomic-embed-text:v1.5")
        st.session_state.vectorstore = Chroma(
            persist_directory=CHROMA_DB_PATH, embedding_function=embeddings
        )

    # Sidebar
    st.sidebar.header("⚙️ Dữ liệu từ Zabbix")
    if st.sidebar.button("🔄 Lấy dữ liệu từ Zabbix"):
        try:
            hosts_data = collect_zabbix_data()
            if not hosts_data:
                st.sidebar.warning("⚠️ Không có host nào được trả về.")
            else:
                st.session_state.vectorstore = index_hosts_into_vectorstore(
                    hosts_data, st.session_state.vectorstore
                )
                st.sidebar.success("✅ Đã nạp dữ liệu từ Zabbix vào Chroma DB!")
        except Exception as e:
            st.sidebar.error(f"❌ Lỗi khi lấy dữ liệu: {e}")

    # Q&A
    user_question = st.text_input("Nhập câu hỏi:")
    if user_question:
        handle_user_question(user_question)

# =========================
#  Run
# =========================
if __name__ == "__main__":
    main()
