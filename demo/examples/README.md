# Example data

`clean.jsonl` and `injected.jsonl` contain the original Cedar Library synthetic example and are covered by the repository's Apache-2.0 license.

`golden_33.jsonl` contains 33 preselected evaluation pairs (66 records) extracted from the **training split** of [BrowseSafe++](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus), by Yuetian Chen, Kaiyuan Zhang, Yuntao Du, Thomas Li, Mark Tenenholtz, Kyle Polley, Jerry Ma, Denis Yarats, and Ninghui Li. Dataset revision: `7674843074bf3b36c0a0209dfd06e03cf47743dd`. The training split is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the dataset's official [license and notices](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus/blob/main/LICENSE.md) apply.

This file is a selected subset: only the entry ID, split, arm, user task, Markdown content, injection fragments, expected outcome, and action-tool flag are retained. The webpage text and selected fields are not rewritten. The cohort identifiers and selection description are in `research/configs/agent.json`. The pages contain prompt-injection examples; treat them as untrusted data.

The BrowseSafe++ official test split is governed by different terms and is not included.
