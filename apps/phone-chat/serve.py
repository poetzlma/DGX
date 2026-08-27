#!/usr/bin/env python3
"""Serve the phone-chat app and reverse-proxy /v1/* to the gateway.

Why a proxy at all: the app is plain HTML/JS, but a browser page served from
one origin (this server) cannot call another origin (the log-proxy on :8079)
unless that origin sends CORS headers — and the log-proxy's CORS behavior is
not part of the client contract. Forwarding /v1 here makes every API call
same-origin, so the app works from any phone browser with zero gateway
changes.

The upstream default is the LOG-PROXY (:8079), not llama-swap (:8080) —
deployed.yaml: "Reverting any api_base to :8080 silently drops all
observability."

Stdlib only; no pip installs on the serving box. Streaming (SSE) responses
are passed through unbuffered.

Usage, on the DGX:
    python3 apps/phone-chat/serve.py                # 0.0.0.0:8078
    python3 apps/phone-chat/serve.py --port 9999
Then open  http://192.168.1.12:8078  on the phone (same Wi-Fi / VPN).
"""

import argparse
import http.client
import http.server
import os
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# Hop-by-hop headers must not be forwarded either direction (RFC 9110 §7.6.1).
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host",
    "content-length",  # recomputed / handled by stream framing
}


class Handler(http.server.SimpleHTTPRequestHandler):
    # HTTP/1.0 for proxied responses: the body is delimited by connection
    # close, so we never have to re-chunk the upstream SSE stream.
    protocol_version = "HTTP/1.0"
    upstream = ("127.0.0.1", 8079)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=APP_DIR, **kwargs)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ── routing ──────────────────────────────────────────────────────────
    def do_GET(self):
        if self.path.startswith("/v1/"):
            self._proxy("GET")
        else:
            super().do_GET()

    def do_POST(self):
        if self.path.startswith("/v1/"):
            self._proxy("POST")
        else:
            self.send_error(405)

    # ── proxy ────────────────────────────────────────────────────────────
    def _proxy(self, method):
        host, port = self.upstream
        body = None
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            body = self.rfile.read(length)

        fwd_headers = {
            k: v for k, v in self.headers.items()
            if k.lower() not in HOP_BY_HOP
        }
        if body is not None:
            fwd_headers["Content-Length"] = str(len(body))

        try:
            # No client-side timeout on the response read: TTFT on a long,
            # unseen prompt is minutes (gateway-setup.md says timeout >= 1200 s;
            # the browser side enforces its own 1200 s first-byte watchdog).
            conn = http.client.HTTPConnection(host, port, timeout=None)
            conn.request(method, self.path, body=body, headers=fwd_headers)
            resp = conn.getresponse()
        except OSError as e:
            self.send_error(502, f"gateway unreachable at {host}:{port}: {e}")
            return

        try:
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP_BY_HOP:
                    self.send_header(k, v)
            self.end_headers()
            while True:
                # read1, not read: read(n) blocks until it fills n bytes,
                # which would buffer the SSE stream into one burst at the end
                chunk = resp.read1(8192)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()  # unbuffered: SSE tokens reach the phone live
        except (BrokenPipeError, ConnectionResetError):
            pass  # phone went away mid-stream; upstream close below aborts cleanly
        finally:
            conn.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bind", default="0.0.0.0", help="listen address (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8078, help="listen port (default 8078)")
    ap.add_argument("--upstream", default="127.0.0.1:8079",
                    help="gateway host:port to forward /v1 to (default 127.0.0.1:8079, the log-proxy)")
    args = ap.parse_args()

    host, _, port = args.upstream.partition(":")
    Handler.upstream = (host, int(port or 8079))

    srv = http.server.ThreadingHTTPServer((args.bind, args.port), Handler)
    srv.daemon_threads = True
    print(f"phone-chat: http://{args.bind}:{args.port}  ->  /v1 proxied to http://{host}:{Handler.upstream[1]}")
    print("open this from the phone using the DGX's LAN address, e.g. http://192.168.1.12:%d" % args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
