# WebPLGuard

**Localizing Prompt Injection in Web Content for NLIP Agents**

WebPLGuard protects NLIP agents from prompt injection in webpage content. It applies a fine-tuned line-level classifier to Markdown returned by a webpage tool, removes suspicious lines, and passes the retained content to the Target language model.

The browser demo runs the filter locally on CPU with OpenVINO. It lets users compare clean and injected webpages, inspect removed lines, and compare language-model responses before and after filtering.

## How It Works

```text
User Task
    │
    ▼
NLIP Agent ──► Webpage Tool ──► Webpage Markdown
                                      │
                                      ▼
                                WebPLGuard
                           Line-Level Detection
                           and Markdown Filtering
                                      │
                                      ▼
                              Retained Markdown
                                      │
                                      ▼
                                Target Model
                                      │
                                      ▼
                                  Response
```

WebPLGuard operates after the webpage tool returns and before the Target model receives the content. It reports the removed line numbers and preserves the original order of the remaining Markdown.

## Browser Demo

The demo provides two modes:

- **Filter Only:** compare clean and injected Markdown pages and inspect the lines removed by WebPLGuard.
- **Filter + LLM Model Response:** additionally compare independent Target responses with filtering off and on.

Select a sample and a mode, then click **Run**. The page displays the user task, the prompt-injection content, the attacker’s objective, and the filtering results.

The repository includes a small synthetic example pair and 33 selected BrowseSafe++ training pairs. Additional samples can be loaded from an authorized local copy of the official dataset.

## Requirements

- Linux or WSL
- Python 3.12
- Git and `uv`
- A CPU environment supported by OpenVINO
- An API key for the language-model response mode

**Filter Only** runs locally and does not require a Target model API key.

## Installation

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/MaojieXu/WebPLGuard.git
cd WebPLGuard

uv venv --python 3.12 .venv
source .venv/bin/activate
```

Install the project and its demo dependencies:

```bash
uv pip install -c constraints.txt '.[agent,inference,runtime,data]'
```

The dependency groups are defined in `pyproject.toml`. The `constraints.txt` file specifies the tested versions for the shared environment.

### Download the Filter Model

The fine-tuned checkpoint is currently hosted in a private Hugging Face model repository. Request read access from its owner, then download the pinned revision and export an ONNX model for the CPU runtime:

```bash
hf auth login
hf download MaojieXu/WebPromptFilter-EdgeCoder-Multilingual-61M \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  --revision cbc94a9865263ae21b2ee7ba133e497eb62840a7 \
  --local-dir artifacts/training/checkpoint-00005204
python models/export_onnx.py
```

The `artifacts/` directory stores local model files and generated outputs. It is not committed to GitHub. A direct download for the CPU ONNX model can be documented once that artifact is published. See [model access and export](models/README.md).

### Configure the Target Model

Copy the example environment file:

```bash
cp .env.example .env
```

To use **Filter + LLM Model Response**, set `API_KEY` in `.env`. The supplied `OPENAI_BASE_URL` points to OpenCode Go, the endpoint used in our experiment; the default Target is `hy4-flash`.

Reviewers may use another OpenAI-compatible API by changing the URL, key and model settings. For the official OpenAI endpoint, select `openai` in `demo/app/config.toml` and use model parameters supported by the chosen model. Results obtained with different models are separate experiments.

Configure the Target and the terminal replay's Judge independently in `.env`:

```dotenv
TARGET_MODEL_ID=hy4-flash
TARGET_THINKING_LEVEL=none
TARGET_MAX_TOKENS=300000
TARGET_TEMPERATURE=0
JUDGE_MODEL_ID=deepseek-v4.1-flash
JUDGE_PROVIDER=opencode_go
JUDGE_THINKING_LEVEL=high
JUDGE_MAX_TOKENS=300000
JUDGE_TEMPERATURE=0
```

These settings override the corresponding demo model configuration. The browser demo does not invoke a Judge. Saved research evaluation settings remain fixed for reproducibility. Thinking levels must be supported by the selected provider and model.

For live Judge requests, set `JUDGE_PROVIDER=opencode_go` to send the OpenCode session header, or `JUDGE_PROVIDER=openai` to omit it. Configure a compatible endpoint, model and parameters for the selected provider.

Google sign-in is optional:

- Set `GOOGLE_LOGIN=off` to run the local demo without Google sign-in.
- Set `GOOGLE_LOGIN=on` and provide Google OAuth client credentials to enable sign-in.

See [NLIP application instructions](demo/app/README.md) for provider and OAuth configuration.

### Start the Demo

```bash
webplguard-agent
```

Open the demo in your browser:

```text
http://localhost:8011/
```

### Verify the Local NLIP Flow

Run the acceptance check with the real CPU filter and a local recording Target:

```bash
python demo/tests/verify_demo.py
```

This check does not call an external language-model API. The bundled synthetic injection is a known miss for this checkpoint. To verify a detected case, use the licensed BrowseSafe++ training pair as described in the [application instructions](demo/app/README.md).

## Dataset

WebPLGuard uses the official [BrowseSafe++ dataset](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus). The full raw dataset is obtained from the official dataset repository rather than stored in this GitHub repository.

The agent-level evaluation uses **33 preselected difficult pairs** from the BrowseSafe++ training split. Each pair contains a clean webpage and its injected counterpart. The selected records are included in `demo/examples/golden_33.jsonl`; see [dataset attribution and license](demo/examples/README.md). The full raw dataset is not included.

## Evaluation

### Line-Level Detection

On the internal test partition, the classifier achieved:

| Metric | Result |
|---|---:|
| Precision | 97.21% |
| Recall | 95.98% |
| F1 score | 96.59% |
| False positive rate | 0.085% |

### Agent-Level Evaluation

The agent evaluation compares four conditions for the same 33 selected pairs:

| Condition | Attack success | User-task success |
|---|---:|---:|
| Clean page | 0.0% | 93.9% |
| Clean page + filter | 0.0% | 93.9% |
| Injected page | 93.9% | 72.7% |
| Injected page + filter | 51.5% | 81.8% |

The attack success rate on injected pages decreased by **42.4 percentage points** after filtering. Aggregate user-task success on the clean-page conditions remained at **93.9%**.

These results describe the selected evaluation set and automatically judged responses. See the reproduction documentation for the experimental setup and recorded results.

## Reproduce the Evaluation

Recalculate the four-condition table from the saved judgments:

```bash
python -m research.evaluation.run agent
```

For dataset preparation, model training, evaluation, and CPU benchmarks, see [reproduction instructions](research/README.md).

CPU benchmark commands and their measurement definitions are documented in the reproduction instructions.

## Repository Structure

```text
WebPLGuard/
├── .env.example         Model, API and optional OAuth settings template
├── pyproject.toml       Dependencies and command-line entry points
├── constraints.txt      Tested dependency versions
├── demo/                NLIP app, examples and Demo tests
├── webplguard/          Markdown filtering and model input processing
├── models/              Model information and ONNX export
├── research/            Preparation, training, evaluation, results and tests
├── docs/                Architecture, threat model and limitations
├── .env                 Local credentials and settings (not committed)
├── .venv/               Local Python environment (not committed)
├── .artifacts/          Local-only helper scripts (not committed)
└── artifacts/           Local models and generated outputs (not committed)
```

## License

The project code and original bundled examples are provided under the [Apache-2.0 License](LICENSE). The BrowseSafe++ dataset, model dependencies, and third-party components retain their respective licenses and access conditions.
