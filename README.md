# Local LLM Timing

A small command-line benchmark for an already-running local language model server. It measures how long an OpenAI-compatible streaming request takes to show readable text and how long it takes to finish. It needs Python 3.9+ and no third-party packages.

## Run

With your server running, use a model identifier the server recognizes. The default base URL is for an [Ollama OpenAI-compatible server](https://docs.ollama.com/api/openai-compatibility). For another server such as [oMLX](https://github.com/jundot/omlx), pass its configured loopback base URL and model identifier.

```sh
python3 local_llm_timing.py \
  --base-url http://127.0.0.1:11434/v1 \
  --model YOUR_LOCAL_MODEL_ID \
  --prompt 'List three ways to keep a houseplant healthy.' \
  --warmup 1 --runs 5 --max-tokens 128 > timing.json
```

The tool appends `/chat/completions` to the base URL. It connects directly to an HTTP loopback address, without proxies or redirects. `localhost` maps to IPv4 loopback; use `[::1]` explicitly for IPv6. It is intended for local servers that do not require API credentials. Prompts are sent to the server but are not written to the result, and neither is the generated text. Use synthetic prompts: shell history and server logs may retain the input.

## Read the results

- **First content:** time from before making the request to the first complete stream event with non-whitespace visible text. Role-only and reasoning-only events do not count.
- **Total:** time from the same start to `[DONE]`, or to the clean response end if the server provided a finish reason instead.
- **Medians:** calculated over measured runs only. Requests are sequential and each uses a new HTTP connection. `--timeout` controls the connection or idle socket timeout, not a hard cap on an actively streaming run.

Compare like for like: use the same hardware, model and quantization, prompt, output limit and warmup schedule. These timings include the client and the server's streaming behavior, not just model compute. They are not per-token timings or throughput measurements: a stream event can carry more than one token. Identical repeated prompts may benefit from the server's prefix cache. For a cold-start comparison, use `--warmup 0 --runs 1` and restore the same initial server/model cache state before each measurement.

## Tests

```sh
python3 -B -m unittest -v
```

The integration tests launch a synthetic loopback server and exercise the CLI. They do not download models or require a running Ollama or oMLX instance.

## License

[MIT](LICENSE)
