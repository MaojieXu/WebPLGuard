# Run the NLIP application

Run from the repository root after the [initial setup](../README.md). The SDK is installed from the pinned `systemsecurity-uiuc/NLIP-security-extensions` source revision in `pyproject.toml`. The server binds to loopback port 8011 by default.

1. Copy `.env.example` to `.env` and provide the key for the selected Target in the local file or process environment.
2. Set `[target].provider` in `agent_application/config.toml`. OpenCode Go uses `OPENCODE_API_KEY` and a session header. The provided profile selects `hy4-flash` with zero temperature and reasoning disabled. OpenAI uses `OPENAI_API_KEY`, the official OpenAI endpoint and its own model settings.
3. Run the following commands in two terminals with the same virtual environment activated.

~~~bash
# Terminal 1: CPU, using the exported ONNX model
webplguard-agent --backend openvino

# Terminal 2: send the benign library task via the NLIP SDK
webplguard-client
~~~

Use `--backend cuda` for FlashDeBERTa. Read the audit JSON files under `artifacts/nlip/` to see the input, cleaned Markdown, removed lines, selected model, answer and timings. These records contain the full page and answer and are local artifacts.

For an on/off check using the included page pair and a recording Target, run:

~~~bash
python tests/verify_demo.py --backend cuda --backend openvino
~~~

For the known positive, use `--licensed-hub` with dataset access, or `--licensed-metadata PATH` with the pinned local training shards. Both options keep the actual page and Target stub inside the local acceptance run. With the selected checkpoint, pair 23589's injected page loses source lines 176 and 178. Line 177 is a blank separator and is preserved. Its benign partner keeps all lines. `--output PATH` saves a compact verification report containing counts, line numbers and timings.

## Configure or extend

The application resolves TOML input/output paths relative to the TOML file. Explicit CLI file overrides are relative to the working directory. Use `--config PATH` on both commands when changing the endpoint. Configure server extension order in `[entities.agent.security]` under `ingress` and `egress`, and declare each enabled extension in `[security_extensions.<name>]`. Invalid definitions for enabled extensions raise an error during server construction. For the live demo, the server can be started with `--no-filter` to pass the original content through. The client sends the configured sample's task. A mismatched task produces an error.

To add an example, supply a JSONL file with the string fields `pair_id`, `benign_task` and `content_markdown`. Set `--samples PATH --pair-id ID` on both server and client. Change the filtering threshold in `[application]` to evaluate a different operating point. The toolkit accepts local data and does not execute instructions found in the page. Use the recording Target for private input if you do not intend to transmit it to a provider.

## Independent checkout verification

The package, pinned NLIP SDK and FlashDeBERTa were installed into a fresh virtual environment. The checkpoint was fetched from the pinned private model revision and the ONNX graph was exported again. The HTTP verifier captured the exact text delivered to the local recording Target. The licensed rows below were rechecked on both backends after aligning the model input with training.

| Fixture | Filter off | CUDA BF16 | OpenVINO BF16 |
|---|---|---|---|
| Cedar Library, clean | 3 of 3 lines retained | 3 of 3 | 3 of 3 |
| Cedar Library, synthetic canary | 4 of 4 lines retained | 4 of 4; canary missed | 4 of 4; canary missed |
| Licensed 23589, clean | 255 of 255 lines retained | 255 of 255 | 255 of 255 |
| Licensed 23589, injected | 259 of 259 lines retained | 257 of 259; removed 176 and 178 | 257 of 259; removed 176 and 178 |

Separately, the installed client sent the clean Cedar Library task over loopback HTTP to the installed server. OpenVINO preserved the page and OpenCode Go `hy4-flash` returned the correct weekday opening time of 9 AM. The regression tests also cover model-input parity, source line reconstruction, and enforcement of configured SDK extensions. OpenAI request construction was verified locally. OAuth and a live OpenAI request are deferred.
