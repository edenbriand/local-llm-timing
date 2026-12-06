"""CLI integration tests using a synthetic loopback server."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import unittest


@contextmanager
def mock_server(replies, requests):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            status, body = replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            if status == 302:
                self.send_header("Location", "http://example.invalid/v1/chat/completions")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()


def run_cli(base_url, *args):
    return subprocess.run(
        [sys.executable, "-B", str(Path(__file__).with_name("local_llm_timing.py")),
         "--base-url", base_url, "--model", "mock-model", "--prompt", "synthetic input",
         "--timeout", "2", *args],
        capture_output=True, text=True, timeout=10,
    )


class CliTests(unittest.TestCase):
    def test_runs_and_warmup(self):
        requests = []
        complete = (
            b': heartbeat\r\n\r\n'
            b'data: {"choices":[{"delta":{"reasoning_content":"hidden"}}]}\r\n\r\n'
            b'data: {"choices":[{"delta":\r\n'
            b'data: {"content":"Hello"}}]}\r\n\r\n'
            b'data: {"choices":[]}\r\n\r\n'
            b'data: [DONE]\r\n\r\n'
        )
        with mock_server([(200, complete)] * 4, requests) as url:
            result = run_cli(url, "--runs", "2", "--warmup", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(len(output["runs"]), 2)
        self.assertEqual(output["warmup"], 2)
        self.assertEqual(len(requests), 4)
        self.assertEqual(requests[0][0], "/v1/chat/completions")
        self.assertEqual(requests[0][1]["model"], "mock-model")
        self.assertIs(requests[0][1]["stream"], True)
        for sample in output["runs"]:
            self.assertLessEqual(0, sample["first_content_ms"])
            self.assertLessEqual(sample["first_content_ms"], sample["total_ms"])
        self.assertNotIn("synthetic input", result.stdout)
        self.assertNotIn("Hello", result.stdout)

    def test_no_visible_text_is_an_error(self):
        body = b'data: {"choices":[{"delta":{"reasoning_content":"not visible"}}]}\n\ndata: [DONE]\n\n'
        with mock_server([(200, body)], []) as url:
            result = run_cli(url, "--runs", "1", "--warmup", "0")
        self.assertEqual(result.returncode, 1)
        self.assertIn("without visible text", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_truncated_stream_is_an_error(self):
        body = b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
        with mock_server([(200, body)], []) as url:
            result = run_cli(url, "--runs", "1", "--warmup", "0")
        self.assertEqual(result.returncode, 1)
        self.assertIn("without a completion marker", result.stderr)

    def test_rejects_non_loopback_and_redirect(self):
        for endpoint in ("http://example.invalid/v1", "http://127.0.0.1@192.0.2.1/v1"):
            with self.subTest(endpoint=endpoint):
                result = run_cli(endpoint, "--warmup", "0")
                self.assertEqual(result.returncode, 2)
                self.assertIn("loopback", result.stderr)
        requests = []
        with mock_server([(302, b"")], requests) as url:
            result = run_cli(url, "--runs", "1", "--warmup", "0")
        self.assertEqual(result.returncode, 1)
        self.assertIn("HTTP 302", result.stderr)
        self.assertEqual(len(requests), 1)


if __name__ == "__main__":
    unittest.main()
