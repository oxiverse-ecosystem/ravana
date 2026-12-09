"""Counting HTTP proxy in front of the IntentForge gateway.

Writes one line per forwarded request to the log path given in argv[2]:
  <unix_ts> <path>
Exits cleanly on SIGTERM. Used so live-web request counts are EXTERNAL
evidence (gateway-side), not instrumentation patched into RAVANA's classes —
two attempts at in-process counting hung the engine.
"""
import http.server
import socketserver
import sys
import time
import urllib.request

TARGET = "http://localhost:4001"
LOGPATH = sys.argv[2]
PORT = int(sys.argv[1])


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        with open(LOGPATH, "a", encoding="utf-8") as fh:
            fh.write("%.3f %s\n" % (time.time(), self.path))
        try:
            req = urllib.request.Request(TARGET + self.path,
                                         headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as r:
                body = r.read()
                code = r.status
        except Exception as e:
            body = ('{"error": "%s"}' % str(e).replace('"', "'")).encode()
            code = 502
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


with Server(("127.0.0.1", PORT), Handler) as httpd:
    print("proxy on %d -> %s, log %s" % (PORT, TARGET, LOGPATH), flush=True)
    httpd.serve_forever()
