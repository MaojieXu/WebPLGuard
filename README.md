# WebPLGuard

**Localizing Prompt Injection in Web Content for NLIP Agents**

WebPLGuard filters a webpage after an NLIP agent reads it and before the agent sends it to its Target model. A local EdgeCoder-Multilingual-61M classifier scores Markdown line fragments. The output contains the retained Markdown, one-based removed line numbers and the number of model windows. CUDA uses FlashDeBERTa. The CPU deployment uses OpenVINO with BF16 and eight inference threads.

## Quick start

Run the commands in a Linux or WSL checkout with Python 3.12, Git and uv. The fine-tuned checkpoint is hosted in a private Hugging Face model repository. Obtain read access from the owner or supply the four inference files from the trained checkpoint. The two repositories have separate access controls. [Model and data access](models/README.md)

~~~bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -c constraints.txt '.[agent,inference,runtime,data]'
hf auth login
hf download MaojieXu/WebPromptFilter-EdgeCoder-Multilingual-61M \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  --revision cbc94a9865263ae21b2ee7ba133e497eb62840a7 \
  --local-dir artifacts/training/checkpoint-00005204
python models/export_onnx.py
python tests/verify_demo.py --backend openvino
~~~

This exercises the NLIP HTTP endpoint with the real CPU filter, the two redistributable examples and a local recording Target. The output reports each condition's retained and removed line counts. The short synthetic canary is a documented miss for the pinned model. To see the filter catch a known positive, authenticate with access to the upstream BrowseSafe++ **training partition** and run the same verifier on its fixed case:

~~~bash
python tests/verify_demo.py --backend openvino --licensed-hub
~~~

For CUDA BF16 on a supported NVIDIA GPU, install the CUDA extra into a CUDA-enabled PyTorch environment and run the verifier with `--backend cuda`. Supply the flag twice to test both backends. For a live model response, configure a provider and start the server and client in separate terminals. [NLIP server, client and audit instructions](agent_application/README.md)

## Python interface

~~~python
from pathlib import Path
from webplguard import MarkdownFilter

detector = MarkdownFilter(
    Path("artifacts/training/checkpoint-00005204"),
    device="cpu", precision="bf16", threads=8,
    onnx_model=Path("artifacts/models/deberta_fp32.onnx"),
)
result = detector.filter("What time does Cedar Library open?", "# Hours\nWeekdays: 9 AM.\n")
print(result["cleaned_markdown"], result["removed_lines"], result["window_count"])
~~~

For CUDA, construct `MarkdownFilter(checkpoint)`. Load it once per service. If sharing the CPU instance across concurrent requests, serialize calls as the shipped agent does. The input is task text and Markdown. A flagged line is removed together with its line ending, and retained text keeps its original order.

## Reproduce the evaluation

From the repository root, `python -m reproduce.evaluate_agent` regenerates the published four-condition table using only Python and the saved judgments. On the selected 33 difficult pairs, attack success was 31/33 on injected pages and 17/33 on filtered injected pages. The two benign arms each had 31/33 successful user tasks. The line detector's F1 was 96.59% against automatically mapped labels on the separate internal test partition. [Commands, datasets, parameters and limitations](reproduce/README.md) · [Recorded results](reproduce/results/README.md)

## Repository guide

| Path | Purpose |
|---|---|
| `src/webplguard/` | Filtering API and shared tokenizer/window rules |
| `agent_application/` | NLIP server, client, webpage tool, Target adapters and configuration |
| `models/` | Model access, pinned manifest and ONNX export |
| `examples/` and `tests/` | Synthetic webpage pair and local acceptance checks |
| `reproduce/` | Data preparation, training, evaluation and inference benchmarks |
| `docs/` | [Architecture](docs/architecture.md), [threat model](docs/threat-model.md) and [limitations](docs/limitations.md) |

Code and the original Cedar Library fixtures are provided under [Apache-2.0](LICENSE). External datasets, checkpoints and dependencies retain their respective terms.
