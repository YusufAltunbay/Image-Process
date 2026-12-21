"""python -m web [port]"""
import sys

import uvicorn

if __name__ == "__main__":
    # Yalnızca bu bilgisayardan erişilir (yüz görüntüleri işleniyor).
    uvicorn.run("web.server:app", host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8000,
                log_level="warning")
