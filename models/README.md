# Model access and ONNX export

The exact filter used in the experiments is `checkpoint-00005204`. Its private model repository is [MaojieXu/WebPromptFilter-EdgeCoder-Multilingual-61M](https://huggingface.co/MaojieXu/WebPromptFilter-EdgeCoder-Multilingual-61M). Request HF read access from the owner if needed and authenticate locally. The [manifest](manifest.json) lists the pinned revision, inference files, base model, labels, window budgets and threshold. In the migration check, the four downloaded files matched the historical experiment checkpoint byte for byte.

~~~bash
hf auth login
hf download MaojieXu/WebPromptFilter-EdgeCoder-Multilingual-61M \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  --revision cbc94a9865263ae21b2ee7ba133e497eb62840a7 \
  --local-dir artifacts/training/checkpoint-00005204
~~~

If you already have the trained checkpoint, copy these four files into that directory. Another option is to [train your own checkpoint](../reproduce/README.md) and set `application.checkpoint` to its directory. The base checkpoint alone does not supply the fine-tuned line classifier.

## Select a backend

- **CUDA.** Install the `cuda` extra with CUDA-enabled PyTorch and a BF16-capable GPU. Select `cuda` in the agent configuration or CLI. It loads the checkpoint and tokenizer directly.
- **OpenVINO CPU.** Install the `inference,runtime` extras. Export once with `python models/export_onnx.py`. The dynamic ONNX graph holds FP32 weights, and the CPU runtime requests BF16 inference with eight threads and one stream. Keep the checkpoint tokenizer files available. Select `openvino` in the agent CLI. On other CPUs confirm support and usable latency on that machine.

The exporter refuses to overwrite an existing output. To choose different paths use `--checkpoint PATH --output PATH` and set the matching TOML paths for the agent. Model files and local outputs belong under `artifacts/`.

## Attribution

The [base model](https://huggingface.co/knowledgator/EdgeCoder-Multilingual-61M) is provided by Knowledgator. The fine-tuned model card lists Apache-2.0 and describes training on the BrowseSafe++ training partition by Yuetian Chen and collaborators. Access and attribution instructions for that dataset are provided by the [BrowseSafe++ authors](https://browsesafe.perplexity.ai/about/). The demo's private-data verifier reads the selected training entries using the reviewer's authorized access.
