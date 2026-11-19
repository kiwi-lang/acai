"""A stand-in ComfyUI server for the hub tests: the same CLI flags and HTTP API shape.

POST /prompt   → writes ``<output>/<id>.png`` containing the submitted graph (JSON), or a 400
                 with node_errors when a string input contains "FAIL_VALIDATION"
GET  /history/<id> → outputs (or an execution_error when a string contains "FAIL_RUN",
                     or when a LoadImage input is not in the input directory)
"""

import argparse
import json
import os
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

p = argparse.ArgumentParser()
p.add_argument("--listen", default="127.0.0.1")
p.add_argument("--port", type=int, required=True)
p.add_argument("--output-directory", required=True)
p.add_argument("--input-directory", required=True)
p.add_argument("--temp-directory")
p.add_argument("--user-directory")
p.add_argument("--extra-model-paths-config")
p.add_argument("--disable-auto-launch", action="store_true")
args = p.parse_args()
assert os.path.isdir(args.user_directory), "ComfyUI exits on a missing --user-directory"
HISTORY = {}


def strings(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from strings(v)
    elif isinstance(node, str):
        yield node


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/history/"):
            pid = self.path.rsplit("/", 1)[1]
            return self._send(200, {pid: HISTORY[pid]} if pid in HISTORY else {})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        graph = body["prompt"]
        texts = list(strings(graph))
        if any("FAIL_VALIDATION" in t for t in texts):
            return self._send(400, {"error": {"message": "Prompt outputs failed validation"},
                                    "node_errors": {"6": {"errors": [{"message": "bad value",
                                                                      "details": "text"}]}}})
        pid = uuid.uuid4().hex
        missing = [n["inputs"]["image"] for n in graph.values()
                   if n.get("class_type") == "LoadImage"
                   and not os.path.isfile(os.path.join(args.input_directory, n["inputs"]["image"]))]
        if any("FAIL_RUN" in t for t in texts) or missing:
            HISTORY[pid] = {"outputs": {}, "status": {"status_str": "error", "completed": False, "messages": [
                ["execution_error", {"node_type": "LoadImage" if missing else "KSampler",
                                     "exception_message": f"missing {missing}" if missing else "boom"}]]}}
        else:
            name = f"{pid}.png"
            with open(os.path.join(args.output_directory, name), "w") as f:
                json.dump(graph, f)
            HISTORY[pid] = {"outputs": {"9": {"images": [{"filename": name, "subfolder": "", "type": "output"}],
                                              "text": ["not a file list"]}},
                            "status": {"status_str": "success", "completed": True, "messages": []}}
        return self._send(200, {"prompt_id": pid, "number": 1})


ThreadingHTTPServer((args.listen, args.port), H).serve_forever()
