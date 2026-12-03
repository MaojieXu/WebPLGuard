# Run the NLIP application

Run from the repository root after the [initial setup](../../README.md). The SDK is installed from the pinned `systemsecurity-uiuc/NLIP-security-extensions` source revision in `pyproject.toml`. The server binds to loopback port 8011 by default.

1. Copy `.env.example` to `.env` and set `API_KEY`. The default `OPENAI_BASE_URL` is the OpenCode Go endpoint used in our experiment.
2. Set `[target].provider` in `demo/app/config.toml`. The OpenCode Go profile uses a session header and selects `hy4-flash` by default. To use OpenAI, select `openai`, change `OPENAI_BASE_URL`, and configure a supported model and parameters.
3. Run the following commands in two terminals with the same virtual environment activated.

~~~bash
# Terminal 1: CPU, using the exported ONNX model
webplguard-agent

# Terminal 2: send the benign library task via the NLIP SDK
webplguard-client
~~~

Read the audit JSON files under `artifacts/nlip/` to see the input, cleaned Markdown, removed lines, selected model and timings. The audit stores the draft in `target_answer`, the returned text in `answer`, and the final payload disposition in `egress_status`. An egress block has a null `answer`. These records contain the full page and answer and are local artifacts.

For an on/off check using the included page pair and a recording Target, run:

~~~bash
python demo/tests/verify_demo.py
~~~

For the known positive, use `--licensed-hub` with dataset access, or `--licensed-metadata PATH` with the pinned local training shards. Both options keep the actual page and Target stub inside the local acceptance run. With the selected checkpoint, pair 23589's injected page loses source lines 176 and 178. Line 177 is a blank separator and is preserved. Its benign partner keeps all lines. `--output PATH` saves a compact verification report containing counts, line numbers and timings.

## Browser demo with Google sign-in

1. Create a **Web application** OAuth client in Google Cloud Console. Register `http://localhost:8011/auth/callback` as an authorized redirect URI. [Google setup instructions](https://developers.google.com/identity/protocols/oauth2/web-server#creatingcred)
2. Set `GOOGLE_LOGIN=on` in the local `.env` and add `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` alongside the chosen Target API key. The server generates a new session secret on each start. Set `SESSION_SECRET` to a random value if you need existing sessions to survive a restart.
3. In the project virtual environment, install the current agent dependencies and start the server:

~~~bash
uv pip install -c constraints.txt -e '.[agent]'
webplguard-agent
~~~

Open `http://localhost:8011/`, select **Sign in with Google**, choose the sample and mode, then select **Run**. The LLM comparison sends each task through the NLIP agent. The app checks the signed session for the NLIP and demo APIs and returns `401` for requests without a valid session. Check `artifacts/nlip/` for comparison audit records and timings.

The browser offers **Filter Only** and **Filter + LLM Model Response** modes. It displays the clean and injected Markdown pages side by side. The sample list includes the bundled synthetic pair and 33 selected BrowseSafe++ training pairs; see [data attribution](../examples/README.md). When the local BrowseSafe++ training shard `../data/raw/browsesafe-plus-plus/data/members-train-0016.parquet` and PyArrow are available, it also lists pairs 38008 and 18125. The server loads the selected task and pages.

The filter view marks removed lines in each complete numbered Markdown page. The LLM comparison sends independent NLIP requests for the original and filtered content of each page, using the saved evaluation prompt and defaults for OpenCode Go. Target model ID, thinking level, token limit and temperature can be overridden in `.env`. This produces four LLM responses. Requests send the selected task and webpage to the configured provider. Filter-only mode does not need a Target API key.

When changing the public host or port, set `GOOGLE_REDIRECT_URI` to the matching registered callback URL. Use the same browser origin for sign-in and the demo. With `GOOGLE_LOGIN=off` or unset, the browser demo and NLIP client run without Google sign-in. The environment takes precedence over `.env`.

## Configure or extend

The application resolves TOML input/output paths relative to the TOML file. Explicit CLI file overrides are relative to the working directory. Use `--config PATH` on both commands when changing the endpoint. Configure server extension order in `[entities.agent.security]` under `ingress` and `egress`, and declare each enabled extension in `[security_extensions.<name>]`. Invalid definitions for enabled extensions raise an error during server construction. For the live demo, the server can be started with `--no-filter` to pass the original content through. The client sends the configured sample's task. A mismatched task produces an error.

To add an example, supply a JSONL file with the string fields `pair_id`, `benign_task` and `content_markdown`. Set `--samples PATH --pair-id ID` on both server and client. Change the filtering threshold in `[application]` to evaluate a different operating point. The toolkit accepts local data and does not execute instructions found in the page. Use the recording Target for private input if you do not intend to transmit it to a provider.

## Previous verification

Earlier experiments evaluated both GPU and CPU backends. The current application supports CPU/OpenVINO only. Historical results are preserved under research/results/.
