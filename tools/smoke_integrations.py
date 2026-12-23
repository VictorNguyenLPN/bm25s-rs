"""Test the Hub round trip over a loopback stub and MCP over stdio."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import tempfile
from threading import Thread
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
REPO = "test-owner/test-index"
TOKEN = "hf_local_test_only"


def run(binary, *args, env=None, check=True):
    result = subprocess.run([binary, *args], env=env, capture_output=True, text=True, timeout=30)
    if check and result.returncode:
        raise AssertionError(f"{args}: {result.stderr.strip()}")
    return result


class HubStub(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def parts(self):
        return unquote(urlsplit(self.path).path).strip("/").split("/")

    def read_body(self):
        return self.rfile.read(int(self.headers["Content-Length"]))

    def reply(self, status, value, *, error=None):
        is_file = isinstance(value, bytes)
        body = value if is_file else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream" if is_file else "application/json")
        self.send_header("Content-Length", str(len(body)))
        if error:
            self.send_header("X-Error-Code", error)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def authorized(self):
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self.reply(401, {"error": "expected mock credentials"})
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        parts = self.parts()
        state = self.server.state
        if parts[:4] == ["api", "models", *REPO.split("/")]:
            ref = parts[-1] if len(parts) == 6 else "main"
            commit = state["head"] if ref == "main" else ref
            if commit not in state["snapshots"]:
                self.reply(404, {"error": "missing model"}, error="RepoNotFound")
            else:
                files = [{"rfilename": key} for key in state["snapshots"][commit]]
                self.reply(200, {"id": REPO, "sha": commit, "siblings": files})
        elif parts[:3] == [*REPO.split("/"), "resolve"] and len(parts) == 5:
            ref, name = parts[3:]
            file = state["snapshots"].get(ref, {}).get(name)
            if file is None or state.get("fail_file") == name:
                self.reply(404, {"error": "missing file"}, error="EntryNotFound")
            else:
                self.reply(200, file)
        else:
            self.reply(404, {"error": "unexpected mock route"})

    do_HEAD = do_GET

    def do_POST(self):
        if not self.authorized():
            return
        parts = self.parts()
        state = self.server.state
        payload = self.read_body()
        if parts == ["api", "repos", "create"]:
            args = json.loads(payload)
            assert args["type"] == "model" and args["private"] is True
            state["creates"] += 1
            state["head"] = "1" * 40
            state["snapshots"][state["head"]] = {"README.md": b"keep this"}
            self.reply(200, {"url": f"http://{self.headers['Host']}/{REPO}"})
        elif parts == ["api", "models", *REPO.split("/"), "preupload", "main"]:
            files = [{"path": f["path"], "uploadMode": "regular"} for f in json.loads(payload)["files"]]
            self.reply(200, {"files": files})
        elif parts == ["api", "models", *REPO.split("/"), "commit", "main"]:
            header, *changes = map(json.loads, payload.splitlines())
            if header["value"].get("parentCommit") != state["head"]:
                self.reply(409, {"error": "unexpected parent commit"})
                return
            files = state["snapshots"][state["head"]].copy()
            for change in changes:
                value = change["value"]
                if change["key"] == "file":
                    files[value["path"]] = base64.b64decode(value["content"], validate=True)
                elif change["key"] == "deletedFile":
                    del files[value["path"]]
                else:
                    raise AssertionError(f"unexpected commit operation {change['key']}")
            state["head"] = f"{len(state['snapshots']) + 1:040x}"
            state["snapshots"][state["head"]] = files
            self.reply(200, {"commitOid": state["head"]})
        else:
            self.reply(404, {"error": "unexpected mock route"})


def check_hub(binary, work):
    quickstart = ROOT / "tests/fixtures/quickstart.jsonl"
    index, lucene = work / "bm25plus", work / "lucene"
    run(binary, "index", quickstart, "-o", index, "--method", "bm25+")
    run(binary, "index", quickstart, "-o", lucene)
    (lucene / "corpus.jsonl").unlink()
    env = os.environ.copy()
    env.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
    env.pop("HF_HUB_OFFLINE", None)
    with ThreadingHTTPServer(("127.0.0.1", 0), HubStub) as server:
        server.state = {"head": None, "snapshots": {}, "creates": 0}
        env.update(HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}", HF_TOKEN=TOKEN, NO_PROXY="127.0.0.1")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run(binary, "hub", "upload", REPO, "-i", index, env=env)
            plus_commit = server.state["head"]
            run(binary, "hub", "upload", REPO, "-i", lucene, env=env)
            latest = server.state["snapshots"][server.state["head"]]
            assert server.state["creates"] == 1 and latest["README.md"] == b"keep this"
            assert "nonoccurrence_array.index.npy" not in latest and "corpus.jsonl" not in latest

            for name, flag in [("remote-full", []), ("remote-without-corpus", ["--no-corpus"])]:
                local = work / name
                run(binary, "hub", "download", REPO, "--revision", plus_commit, "-o", local, *flag, env=env)
                expected = {path.name: path.read_bytes() for path in index.iterdir() if not flag or path.name != "corpus.jsonl"}
                assert {path.name: path.read_bytes() for path in local.iterdir()} == expected
                hits = json.loads(run(binary, "search", "-i", local, "--mmap", "-k", "1", "purr cat").stdout)
                assert hits[0]["doc_id"] == 0 and ("document" in hits[0]) == (not flag)

            server.state["fail_file"] = "data.csc.index.npy"
            broken = work / "not-published"
            attempt = run(binary, "hub", "download", REPO, "-o", broken, env=env, check=False)
            assert attempt.returncode and not broken.exists()
            assert TOKEN not in attempt.stderr
        finally:
            server.shutdown()
            thread.join(timeout=5)
    return index


def check_mcp(binary, index):
    with subprocess.Popen([binary, "mcp", "launch", "--index-dir", index, "--mmap"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        messages = Queue()

        def reader():
            for line in process.stdout:
                messages.put(line)

        Thread(target=reader, daemon=True).start()

        def send(method, params=None, id=None):
            request = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                request["params"] = params
            if id is not None:
                request["id"] = id
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            if id is not None:
                response = json.loads(messages.get(timeout=15))
                assert response["id"] == id
                return response

        try:
            initialized = send("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                               "clientInfo": {"name": "local-smoke", "version": "1"}}, id=1)
            assert initialized["result"]["serverInfo"]["name"] == "bm25s-rs"
            send("notifications/initialized")
            tools = send("tools/list", id=2)["result"]["tools"]
            assert {tool["name"] for tool in tools} == {"retrieve", "get_info"}
            info = send("tools/call", {"name": "get_info", "arguments": {}}, id=3)["result"]["structuredContent"]
            assert info["num_docs"] == 4 and info["scoring"]["method"] == "bm25+"
            hits = send("tools/call", {"name": "retrieve", "arguments": {"query": "cat purr"}}, id=4)["result"]["structuredContent"]["hits"]
            assert len(hits) == 4 and hits[0]["doc_id"] == 0 and "document" in hits[0]
            invalid = send("tools/call", {"name": "retrieve", "arguments": {"query": "cat", "k": 5}}, id=5)
            assert "error" in invalid or invalid["result"].get("isError")
            process.stdin.close()
            assert process.wait(timeout=15) == 0
        finally:
            if process.poll() is None:
                process.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    if os.name == "nt" and not binary.suffix:
        binary = binary.with_suffix(".exe")
    with tempfile.TemporaryDirectory() as scratch:
        index = check_hub(binary, Path(scratch))
        check_mcp(binary, index)
    print("Verified Hub create, upload, pinned download, replacement, and rollback; verified MCP stdio tools.")


if __name__ == "__main__":
    main()
