#!/usr/bin/env python3
"""Measure streamed responses from a local OpenAI-compatible chat endpoint."""
import argparse
from dataclasses import dataclass
import http.client
from ipaddress import ip_address
import json
import math
from statistics import median
import sys
import time
from urllib.parse import urlsplit


class BenchmarkError(Exception):
    """The endpoint did not return a usable streaming completion."""


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    path: str


def parse_endpoint(value):
    """Construct an HTTP endpoint without DNS, proxy, or redirect hops."""
    if any(ord(char) <= 32 or ord(char) == 127 for char in value):
        raise argparse.ArgumentTypeError("base URL cannot contain whitespace or control characters")
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port if parts.port is not None else 80
        if (
            parts.scheme != "http" or not host or parts.username is not None
            or parts.password is not None or "?" in value or "#" in value
            or "%" in host or port == 0
        ):
            raise ValueError
        host = "127.0.0.1" if host == "localhost" else host
        address = ip_address(host)
        if not address.is_loopback:
            raise ValueError
        path = parts.path.rstrip("/") + "/chat/completions"
        path.encode("ascii")
    except (ValueError, UnicodeError) as exc:
        raise argparse.ArgumentTypeError(
            "use an HTTP loopback base URL such as http://127.0.0.1:11434/v1"
        ) from exc
    return Endpoint(str(address), port, path)


def event_data(response):
    """Yield the data of each complete SSE event, ignoring other SSE fields."""
    limit = 1024 * 1024
    lines = []
    size = 0
    while True:
        line = response.readline(limit + 1)
        if not line:
            return
        if len(line) > limit:
            raise BenchmarkError("stream contains an oversized event line")
        line = line.rstrip(b"\r\n")
        if not line:
            if lines:
                yield b"\n".join(lines)
                lines = []
                size = 0
        elif line == b"data" or line.startswith(b"data:"):
            data = line.partition(b":")[2]
            if data.startswith(b" "):
                data = data[1:]
            size += len(data) + 1
            if size > limit:
                raise BenchmarkError("stream contains an oversized event")
            lines.append(data)


def timed_request(endpoint, payload, timeout):
    connection = http.client.HTTPConnection(endpoint.host, endpoint.port, timeout=timeout)
    try:
        start = time.perf_counter_ns()
        connection.request(
            "POST", endpoint.path, body=payload,
            headers={"Accept": "text/event-stream", "Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise BenchmarkError(f"server returned HTTP {response.status}")
            content_type = response.getheader("Content-Type", "").partition(";")[0]
            if content_type.strip().lower() != "text/event-stream":
                raise BenchmarkError("expected an SSE response (Content-Type: text/event-stream)")
            first = None
            finished = False
            for event in event_data(response):
                arrived = time.perf_counter_ns()
                if not event.strip():
                    continue
                if event == b"[DONE]":
                    finished = True
                    break
                try:
                    chunk = json.loads(event)
                    if not isinstance(chunk, dict):
                        raise ValueError
                    if chunk.get("error"):
                        raise BenchmarkError("server returned an error event")
                    choices = chunk["choices"]
                    if not isinstance(choices, list):
                        raise ValueError
                    for choice in choices:
                        if choice.get("index", 0) != 0:
                            continue
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        if first is None and isinstance(content, str) and content.strip():
                            first = arrived
                        finished |= choice.get("finish_reason") is not None
                except (ValueError, KeyError, AttributeError) as exc:
                    raise BenchmarkError("invalid chat completion event") from exc
            end = time.perf_counter_ns()
    finally:
        connection.close()
    if not finished:
        raise BenchmarkError("stream ended without a completion marker")
    if first is None:
        raise BenchmarkError("stream finished without visible text")
    return {"first_content_ms": (first - start) / 1e6, "total_ms": (end - start) / 1e6}


def bounded_int(low, high):
    def parse(value):
        try:
            number = int(value)
            if low <= number <= high:
                return number
        except ValueError:
            pass
        raise argparse.ArgumentTypeError(f"expected an integer between {low} and {high}")
    return parse


def positive_seconds(value):
    try:
        number = float(value)
        if math.isfinite(number) and 0 < number <= 3600:
            return number
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a timeout greater than 0 and no more than 3600")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", type=parse_endpoint, default="http://127.0.0.1:11434/v1")
    parser.add_argument("--model", required=True, help="model identifier recognized by the server")
    parser.add_argument("--prompt", required=True, help="plain text prompt; not printed in results")
    parser.add_argument("--runs", type=bounded_int(1, 1000), default=5)
    parser.add_argument("--warmup", type=bounded_int(0, 1000), default=1)
    parser.add_argument("--max-tokens", type=bounded_int(1, 1000000), default=128)
    parser.add_argument("--timeout", type=positive_seconds, default=120.0,
                        help="connection or idle socket timeout in seconds (default: 120)")
    args = parser.parse_args(argv)
    if not args.model.strip() or not args.prompt.strip():
        parser.error("--model and --prompt cannot be blank")
    payload = json.dumps({
        "model": args.model, "messages": [{"role": "user", "content": args.prompt}],
        "temperature": 0, "max_tokens": args.max_tokens, "stream": True,
    }).encode("utf-8")
    samples = []
    for phase, count in (("warmup", args.warmup), ("run", args.runs)):
        for index in range(1, count + 1):
            try:
                sample = timed_request(args.base_url, payload, args.timeout)
            except (BenchmarkError, OSError, http.client.HTTPException) as exc:
                print(f"{phase} {index}: {exc}", file=sys.stderr)
                return 1
            if phase == "run":
                samples.append(sample)
    host = args.base_url.host
    if ":" in host:
        host = f"[{host}]"
    print(json.dumps({
        "model": args.model,
        "endpoint": f"http://{host}:{args.base_url.port}{args.base_url.path}",
        "warmup": args.warmup,
        "max_tokens": args.max_tokens,
        "runs": [{key: round(value, 3) for key, value in sample.items()} for sample in samples],
        "median_ms": {
            key.removesuffix("_ms"): round(median(sample[key] for sample in samples), 3)
            for key in ("first_content_ms", "total_ms")
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
