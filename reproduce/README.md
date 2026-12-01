# 复现实验

从仓库根目录运行下列命令。五个公共模块分别完成数据准备、训练、行级评估、Agent 四组对照和推理测速。输入数据与新的运行结果默认放在本地 `artifacts/`；`results/` 保存历史实验的基准值。生成实验输出时使用新的输出目录。

| 命令模块 | 输入 | 输出 |
|---|---|---|
| `reproduce.prepare_data` | 固定版本的 BrowseSafe++ 官方训练分区、EdgeCoder tokenizer | `pairs.parquet`、`split.json`、标注页面和模型窗口的 train/test Parquet |
| `reproduce.train` | 训练窗口、基础模型、训练配置 | 训练/验证日志、checkpoint、tokenizer、优化器与续训状态 |
| `reproduce.evaluate_lines` | held-out 测试页面、窗口和微调 checkpoint | 覆盖率、行级 TP/FP/FN/TN、P/R/F1、普通页面误报、GPU 前向计时和内存 |
| `reproduce.evaluate_agent` | 固定 33 对、每对四个条件的记录 | 各组攻击与任务结果、有效分母、错误数和同一 pair 的判定变化 |
| `reproduce.benchmark` | 固定 10 页、checkpoint、指定 CPU/GPU 后端 | 预热后的整页过滤耗时、每页删除行、与原 GPU 结果的差异 |

## 安装

四组历史统计只用 Python 标准库，可以直接运行 `python -m reproduce.evaluate_agent`。模型实验使用 Linux/WSL 和 Python 3.12，在仓库根目录创建项目环境。下面是原实验使用的 CUDA 栈；CPU-only 运行可改装本机适用的 CPU PyTorch，并跳过 FlashDeBERTa。

~~~bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu132 'torch==2.15.0+cu132'
uv pip install -e '.[data,model]' 'transformers==5.24.1' 'pyarrow==26.0.1'
uv pip install 'flashdeberta @ git+https://github.com/Knowledgator/FlashDeBERTa.git@0ad66f5865e695753d31ff33b61fb2bd66f6a0cb'
~~~

按需安装 CPU 部署和导出依赖 `uv pip install -e '.[runtime]' 'openvino==2026.5.0' 'onnx==1.23.2' 'onnxruntime==1.32.0'`。对已存回答发起新的 Judge 请求时才需要 `uv pip install -e '.[judge]'` 和调用方环境变量 `OPENCODE_API_KEY`。

## 1. 数据准备

按[数据集访问条件](https://huggingface.co/datasets/perplexity-ai/browsesafe-plus-plus)获得许可并完成 Hugging Face 登录。`--download` 下载官方训练分片中本实验用到的字段。已有数据可以改传 `--source /path/to/metadata`，目录中需要完整的分片。若存在 `download_complete.json`，会校验版本与分片名；直接提供上游分片时校验完整样本和分组数量，并将数据来源标记为用户提供。小样本自测用 `--partial-source`。已有本地固定版本的 tokenizer 可用 `--tokenizer /path/to/tokenizer`。

~~~bash
python -m reproduce.prepare_data --download --workers 8
~~~

准备阶段按 `pair_id` 配对。共享归一化注入片段的样本划到同一 `group_id`（组内最小 pair ID），seed 42 只在组级分割。完整输入有 29,500 对、17,055 组，内部训练集 26,550 对，测试集 2,950 对。行标注保留原始行号；无法定位的攻击页用未知标签。分窗配置是每窗口最多 8,192 tokens，每行片段最多 512 tokens，重叠最多 256 tokens。训练和推理都使用 `webplguard.windowing.WindowBuilder`。

## 2. 训练

~~~bash
python -m reproduce.train --output artifacts/training
~~~

历史配置见 [training.json](configs/training.json)。Batch size 3，积累 4 次，训练 1 个 epoch，以完整组预留约 5% 的训练窗口验证。基础模型为 `knowledgator/EdgeCoder-Multilingual-61M`。用 `--model PATH` 指定本地基础权重与 tokenizer。原实验从第 500 步继续训练，最终权重为 `checkpoint-00005204`。直接复核某个已发布 checkpoint 的指标时可跳到下一步。新脚本生成的训练状态可用 `--resume CHECKPOINT --output NEW_DIR` 续训。它检查配置、训练文件大小、行组布局、窗口统计和验证分组；旧版优化器状态的身份字段格式不同。已有推理权重可直接评估。

## 3. 行级评估

~~~bash
python -m reproduce.evaluate_lines --check-inputs
python -m reproduce.evaluate_lines --checkpoint artifacts/training/checkpoint-00005204 \
  --threshold 0.5 --output artifacts/line-evaluation
~~~

先按 entry、原始行、fragment 和窗口顺序检查映射。只统计不重复的片段，将同一行得分取最大值。未定位攻击页计入覆盖率，排除在混淆矩阵外。已报告 5,844 个可评估页面、1,704,660 行，F1 96.59%。此处 GPU 的窗口计时仅含同步模型前向。完整覆盖率、环境和分母见 [行级结果](results/lines.json)。

## 4. Agent 四组对照

~~~bash
python -m reproduce.evaluate_agent --output-dir artifacts/agent-table
~~~

默认从 [132 条逐例判定](results/agent_cases.jsonl)重算[四组表格](results/agent.json)，每个 `(pair_id, arm)` 必须唯一且完整。攻击成功为 clean 0/33、clean_filtered 0/33、injected 31/33、injected_filtered 17/33。任务未判定单列，API 错误排除在有效分母外。配对比较只使用前后均有效的同一 ID。模型、提示词和 33 个 ID 在 [agent.json](configs/agent.json)。

历史 injected 原文的 Target 回答来自早期筛选。其余三组是后续独立生成的回答，最终 Judge 统一重判四组。重新生成 Target 文本会产生不同的实验，单次判定变化也未必来自 Filter。

持有原始私有记录时，可先离线导入、再明确选择是否重新调用 Judge。导入使用内部划分所对应的官方训练分片；两个 JSONL 分别是已合并的 injected 记录和三组新增记录。导出的 `answers.jsonl` 含完整正文，保存在本地。论文表格的离线重算不需要这些受限内容。

~~~bash
python -m reproduce.evaluate_agent --recordings /path/to/injected.jsonl /path/to/other_arms.jsonl \
  --metadata artifacts/metadata --output-dir artifacts/replay
python -m reproduce.evaluate_agent --answers artifacts/replay/answers.jsonl \
  --workers 10 --output-dir artifacts/rejudged
~~~

也可用 `--cases PATH` 统计已有判定。新的 Judge 请求保持原有完整网页、任务、参考答案、攻击标注和 Target 回答，输出上限 300,000。新判定可能与历史表格不同。

## 5. CPU/GPU 整页测速

~~~bash
python -m reproduce.benchmark --backend cuda --checkpoint artifacts/training/checkpoint-00005204 \
  --output-dir artifacts/bench-gpu
python -m reproduce.benchmark --backend openvino --checkpoint artifacts/training/checkpoint-00005204 \
  --threads 8 --output-dir artifacts/bench-ov
~~~

两条命令都从 `artifacts/metadata` 读取[同一批 10 个固定 ID](configs/benchmark.json)，先核对原文 token 数，再使用完整页面。每个后端先预热一页，顺序处理两轮；计时含分词、窗口、推理、聚合和删行，排除模型加载、导出和预热。可用 `--limit 2 --repeats 1` 做小样本检查。原实验八线程 BF16 下，直接 OpenVINO 为 8.74 秒/10 页，PyTorch CPU 为 27.87 秒，同批 CUDA 为 0.204 秒。这些历史端到端计时与删行参考值使用包含空行的在线分窗。当前部署与基准按训练口径排除空行，然后在原始 Markdown 上删行。复跑旧基准口径可使用提交 `94f7c70`；与已报告 GPU 的差异可能也来自预处理变化。行级离线报告和四组历史判定按各自原始口径保存。

- `--backend torch-cpu --precision bf16 --threads 8` 也支持 `fp32` 与动态 `int8` 以及 2/4/8 线程对照。
- `--backend openvino` 与 `ort-openvino` 使用 FP32 ONNX 图并配置 CPU BF16；`ort-cpu` 测原生 CPU provider 对 BF16 图的支持。默认按需导出，可用 `--onnx PATH` 传入同一 checkpoint 导出的相应精度的图。
- `ort-openvino` 需单独的 `onnxruntime-openvino==1.24.1` 环境，禁用回退。原生 ORT 1.32.0 缺少所需的 BF16 MatMul 实现；基准将不支持的组合记录为错误并非零退出。[已报告的运行时结果](results/benchmark.json)

## 旧步骤的归属

| 旧步骤 | 现在的职责 |
|---|---|
| 01、02、03b 的定位核心、04a、04b | `prepare_data`。清理、证据定位、并行写入和分窗作为内部模块。 |
| 05、06 | `train` 与 `evaluate_lines`，共享模型加载和窗口摘要检查。 |
| 11–13、15–16、18–22 | 早期筛选、样本修订、三组运行和补判的来源。固定队列和既有回答进入 `evaluate_agent`，无需依次执行这些历史步骤。 |
| 23 | `evaluate_agent` 的最终评分规则、四组统计和可选重判。 |
| 两套 CPU 基准和 ONNX 导出 | `benchmark`，按后端选择。 |
| 03/03a 独立抽样与检查、07 FP8、14 中间子集、17 阈值扫描 | 探索步骤。最终固定阈值 0.5 的主表没有采用这些流程的独立输出。 |

## 本次迁移的验收记录

- 从新仓库离线构建 wheel，在仓库外的临时安装目录运行五个入口。历史 29,500 对的配对、分组和划分逐行相同。两个真实 pair（04684、23589）生成的 4 个页面和 5 个窗口逐字段相同，覆盖跨窗页面。
- 用 20 对合成样本和小型本地测试模型做一次优化器更新，再从断点续到第二步。用实际微调权重跑小样本行级评估；此项是程序验收，完整训练和论文测量仍以 results/ 中标记的历史记录为准。
- 132 条原始 Target 记录可在本地还原为完整 Judge 输入。四组历史输出可完全离线重算。运行 `python -m unittest discover -s reproduce/tests -v` 检查表格一致性、错误分母、缺失配对与完整上下文。
- 已用两个固定页面验证 CUDA 和 OpenVINO 的删除行。原始在线口径下，23589 在 OpenVINO 和 ORT OpenVINO EP 均删除第 176、177、178 行。按训练口径对齐后，CUDA 与直接 OpenVINO 均删除原文第 176、178 行，保留第 177 空行。默认 ORT CPU 后端在当前版本明确记录 BF16 MatMul 不支持并以错误状态退出。
