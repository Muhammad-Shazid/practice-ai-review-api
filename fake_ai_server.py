"""A pretend AI service for practice. Lets you test the real network path without a real API key.

Usage:  python fake_ai_server.py            (listens on http://127.0.0.1:9100)
Then start the API with:
  $env:AI_API_KEY="fake"; $env:AI_BASE_URL="http://127.0.0.1:9100/v1"

How it behaves, depending on words inside the review:
  SLOWAI   -> waits 5 seconds (the API should give up after 2 and use its own rules)
  BADAI    -> answers in the wrong format (the API should reject it and use its own rules)
  ERRORAI  -> answers with HTTP 500
  anything else -> a proper JSON answer
"""
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        review = body["messages"][-1]["content"]
        if "SLOWAI" in review:
            time.sleep(5)
        if "ERRORAI" in review:
            self.send_response(500)
            self.end_headers()
            return
        if "BADAI" in review:
            content = "Sorry, I cannot do that. HACKED"
        else:
            bad = any(w in review.lower() for w in ("bad", "cold", "late", "terrible"))
            content = json.dumps(
                {"sentiment": "negative" if bad else "positive", "confidence": 0.99, "topics": ["food"]}
            )
        data = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("Fake AI listening on http://127.0.0.1:9100")
    ThreadingHTTPServer(("127.0.0.1", 9100), Handler).serve_forever()
