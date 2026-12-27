"""The MCP wrapper around the real Python worker, driven over stdio as a client would."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/python-mcp.py"


class Client:
    def __init__(self, proc):
        self._proc = proc
        self._id = 0

    def send(self, method, **params):
        self._id += 1
        print(json.dumps(dict(jsonrpc="2.0", id=self._id, method=method, params=params)), file=self._proc.stdin,
              flush=True)
        return self._id

    def notify(self, method, **params):
        print(json.dumps(dict(jsonrpc="2.0", method=method, params=params)), file=self._proc.stdin, flush=True)

    def receive(self):
        return json.loads(self._proc.stdout.readline())

    def python(self, code, **args):
        request = self.send("tools/call", name="python", arguments=dict(code=code, **args))
        reply = self.receive()
        assert reply["id"] == request
        return reply["result"]["content"][0]["text"], reply["result"]["isError"]


@contextmanager
def server(cwd):
    with subprocess.Popen([sys.executable, SCRIPT], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as proc:
        try:
            yield Client(proc)
        finally:
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0


def test_handshake_offers_one_tool_without_freehand_only_features(tmp_path):
    with server(tmp_path) as client:
        client.send("initialize", protocolVersion="2025-06-18")
        assert client.receive()["result"]["protocolVersion"] == "2025-06-18"
        client.notify("notifications/initialized")
        client.send("tools/list")
        tool, = client.receive()["result"]["tools"]
        assert tool["name"] == "python" and tool["inputSchema"]["required"] == ["code"]
        assert "bash.get" not in tool["description"] and "rewind" not in tool["description"]
        client.send("nope")
        assert client.receive()["error"]["code"] == -32601


def test_state_and_helpers_persist_until_reset(tmp_path):
    with server(tmp_path) as client:
        assert client.python("x = 41\nwrite_file('a.txt', 'one\\ntwo\\n')")[1] is False
        text, failed = client.python("print(x + 1); read_file('a.txt', 2)")
        assert text.startswith("42\ntwo\n[exit 0,") and not failed
        text, failed = client.python("bash('echo out; exit 3')")
        assert text.startswith("out") and "[exit 3," in text and failed
        text, failed = client.python("x", reset=True)
        assert "NameError" in text and failed


def test_timeout_and_cancellation_leave_a_usable_server(tmp_path):
    with server(tmp_path) as client:
        client.python("x = 1")
        text, failed = client.python("import time; time.sleep(30)", timeout_s=1)
        assert "timed out: variables are lost" in text and failed
        request = client.send("tools/call", name="python",
                              arguments={"code": "open('started', 'w').close(); import time; time.sleep(30)"})
        while not (tmp_path / "started").exists():
            pass
        client.notify("notifications/cancelled", requestId=request)
        assert client.python("'x' in globals()")[0].startswith("False")


def test_long_output_is_cut_and_invalid_arguments_are_reported(tmp_path):
    with server(tmp_path) as client:
        text, _ = client.python("print('a' * 100_000)")
        assert len(text) < 31_000 and "chars truncated" in text
        assert client.python(None) == ("code must be a string", True)
        for absurd in (0, 10 ** 12):
            assert client.python("1", timeout_s=absurd) == ("timeout_s must be a positive integer up to 86400", True)
