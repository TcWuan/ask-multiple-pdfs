from timeit import main
import requests
import logging

ZABBIX_URL = "http://10.198.1.156/api_jsonrpc.php"
API_TOKEN = "b72d3bc16779810fbd8966a2cb6d848b9f68449a2f75476b2d1340c74688eaa7"  # <-- token của bạn

def get_hosts():
    """Lấy danh sách host từ Zabbix bằng API Token"""
    payload = {
        "jsonrpc": "2.0",
        "method": "host.get",
        "params": {
            "output": ["hostid", "host"],
            "selectInterfaces": ["ip"]
        },
        "id": 1
    }
    headers = {
        "Content-Type": "application/json-rpc",
        "Authorization": f"Bearer {API_TOKEN}"  # ✅ Token gửi qua header
    }
    r = requests.post(ZABBIX_URL, json=payload, headers=headers)
    logging.info(f"get_hosts status: {r.status_code}, response: {r.text}")
    r.raise_for_status()

    result = r.json()
    if "error" in result:
        raise Exception(f"Zabbix API error: {result['error']}")
    return result["result"]

# Test thử
if __name__ == "__main__":
    try:
        hosts = get_hosts()
        for h in hosts:
            print(f"{h['hostid']} - {h['host']} - {h['interfaces'][0]['ip'] if h['interfaces'] else 'No IP'}")
    except Exception as e:
        print(f"❌ Lỗi: {e}")

main() 