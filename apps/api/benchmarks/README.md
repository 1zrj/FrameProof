# Step 9.1～9.2 · 数据准备与检索评测

从 `apps/api` 使用项目虚拟环境运行。首次准备需要联网，只下载 [sources.json](sources.json) 列出的固定版本 JSON、许可或 README，并逐文件校验 SHA-256。缓存位于 `benchmarks/data/raw/<dataset>/`。数据准备不下载视频、调用模型或连接数据库。仅 `run` 的 `--full` 选项启用在线模型及临时库。

```bash
python -m benchmarks.cli prepare --dataset tutorialvqa --download
python -m benchmarks.cli prepare --dataset lecturebench --download

# 缓存就绪后默认离线。两个数据集均支持以下选项。
python -m benchmarks.cli prepare --dataset tutorialvqa
python -m benchmarks.cli prepare --dataset lecturebench --all
python -m benchmarks.cli prepare --dataset lecturebench --seed 7 --output benchmarks/data/other

# 自制样本测试。不要运行带业务库清表夹具的 tests/。
python -m pytest -q --noconftest benchmarks/tests
# 两份缓存就绪后，显式运行真实样本验收。
python -m pytest -q --noconftest benchmarks/tests/verify_pilot.py
ruff check benchmarks
ruff format --check benchmarks
```

`--source <目录>` 可替代默认缓存，指向与上游仓库根目录同构的本地数据。该模式记录实际文件哈希和 `local` 版本，不套用固定版本的校验值或抽查排除表。缺少单课转录时记录并跳过，核心索引文件缺失或固定文件哈希不符时终止。没有选中样本时仍写清单，返回码为 1。

## 150 题配对消融

从 `apps/api` 运行，使用与单次完整检索相同的 Docker 镜像和模型配置。在线采集会发送问题、摘要、候选原文并产生 API 用量。

```bash
python -m benchmarks.cli prepare --dataset tutorialvqa --all
python -m benchmarks.cli prepare --dataset lecturebench --all
python -m benchmarks.cli run --suite ablation --full
# 从本机已有的逐题记录重建报告，不请求模型或启动 Docker
python -m benchmarks.cli run --suite ablation
```

[固定清单](ablation150.json) 以 dev 为限，保留原有 23 题。教学题按种子 42 在视频与目标区间间轮换补足，预先去除 3 个不清楚或偏题的题干，最终 14 个视频 100 题。课程题在原 2 个视频之外，按相同种子从至少含 2 道单段题、2 道多跳题和 1 道不可答题的课程里选 9 个补足配额，最终单段和多跳各 20 题、不可答 10 题。只加载固定视频，校验全量文件哈希。检索和模型调用没有访问答案或证据区间。

每个模块的影响按完整配置减去单独关闭该模块计算。关闭向量时保留相同的抽取摘要和词法召回，跳过向量查询。关闭 Multi-Query 时只查原问题，不做 LLM 改写或本地拆句。关闭精排时保留融合后的本地评分。关闭 MMR 时按相关性降序，同分按时间升序。另跑纯 BM25。各模块的差值依赖其余模块，不可直接相加。

同一题内，输入完全相同的模型请求只执行一次。精排缓存键包含有序的候选节选。请求最多尝试 4 次，单次 HTTP 超时 45 秒，并发上限为 8 题。模型返回非法排列等异常时沿用服务的降级结果，另给出六组均通过执行检查的配对子集。取证据召回率时排除不可答题，计时和成本包含全部题。质量差值按视频整体重抽样 2,000 次，区间不包含模型跨轮波动。

输出在 `benchmarks/data/runs/ablation150/`。逐题检查点置于 `cases/`，中断后同命令可续跑，另做独立实验请指定新 `--output`。查看 `report.md`、`comparison.csv`、`summary.json` 和 `results.jsonl`。配置文件仅记录启动参数，实际用量以汇总和请求记录为准。报价依据[硅基流动价格页](https://www.siliconflow.cn/pricing)，模型或单价改变后需更新费用计算。完整配置最先跑，消融组加回共享的请求时长，向量并发取最长耗时。成本包含重试，索引单独统计，未包含计算资源费用。

## 150 题动态 Multi-Query 与专用精排

沿用上面的全量输入、固定清单、重试与评分规则。在 `apps/api` 运行以下命令。

```bash
# 三组配对，另加一次单独计时。会使用网络、模型和两次独立临时建库
python -m benchmarks.cli run --suite dynamic --full --standalone
# 从已有记录离线生成报告
python -m benchmarks.cli run --suite dynamic
```

在线运行省略 `--standalone` 时只采集三组配对结果。输出位于 `benchmarks/data/runs/dynamic150/`，原消融样本目录保持独立。用新 `--output` 目录重新测量，默认续跑已有记录。独立复跑只运行动态组合，全部重新调用模型，单独输出到 `standalone/`，费用不叠加到任何一组的独立执行估算中。

1. `full` 运行原完整检索，使用 DeepSeek-V3.2 改写和精排。
2. `bge` 保留改写，仅将精排替换为 [BAAI/bge-reranker-v2-m3](https://www.siliconflow.cn/models/BAAI%2Fbge-reranker-v2-m3)。沿用相同的候选与节选上限，按相关性降序校验完整排列，交给现有评分和 MMR。候选不足两条时自动跳过精排。
3. `dynamic` 在 BGE 精排上增加[英文问题路由](runners/dynamic.py)。空白分词至少 25 词、至少两个问号、含比较词或指定复合疑问词时保留原始查询及最多两条改写，其他问题只查原文。规则不读取视频类型、标签、参考答案或证据。只用于评测，生产配置保持原样。

查看 `report.md` 获取配对差值、按视频重采样的区间及独立复跑的实测延迟。`comparison.csv` 和 `results.jsonl` 包含配对实验，独立复跑逐题记录见 `standalone/results.jsonl`，两轮的用量和指标都在 `summary.json`。单独复跑时重新生成改写，质量可能波动。

## 150 题按需 LLM 精排

沿用上面的 dev 清单与模型，重新跑完整流程、动态 Multi-Query + BGE、动态 Multi-Query + BGE + 按需 LLM 三组。只在评测程序内启用，生产检索保持原样。

```bash
# 三组配对，额外独立跑一次按需组合。发送公开评测文本，产生模型用量
python -m benchmarks.cli run --suite cascade --full --standalone
# 离线重新生成报告
python -m benchmarks.cli run --suite cascade
```

沿用原有动态改写判定。候选不足两条时跳过精排。其余题在 BGE 输出后按以下顺序选择首个满足的条件，决定是否追加一次 LLM 精排。

1. 符合动态改写条件。
2. BGE 第一名与融合排序第一名不一致。
3. BGE 前两名的分数 p、q 满足 p(1−q) ≤ 3q(1−p)，包括并列。使用固定比值是为了兼顾分数接近 0 和 1 的情形，分数未做概率校准。

由 [Cascade](runners/dynamic.py) 将按 BGE 排序的至多 10 条候选提交 DeepSeek-V3.2，再把返回次序映射回原候选。沿用生产提示词及 MMR，若 LLM 精排重试后仍失败则保留 BGE 次序，计入降级。每题记录触发原因、前两名分数、首位是否一致、请求与应用结果。未使用标注或题型触发。按需复核改变了精排输入的顺序，即使触发也可能与原完整流程得出不同结果。

输出目录为 `benchmarks/data/runs/cascade150/`。查看 `report.md`、`comparison.csv`、`summary.json`、`results.jsonl` 与 `standalone/results.jsonl`。配对组去重还原计时，单独复跑重新建库并计时。复跑不加入配对置信区间，省略 `--standalone` 时不额外采集。用新 `--output` 目录另做独立实验。比较成本时区分每组独立调用费用和本次实验去重后的总费用。

## 输出与协议

默认写到 `benchmarks/data/pilot/<dataset>/`，`--all` 写到 `benchmarks/data/all/<dataset>/`。相同路径重新运行会覆盖四个文件。自定义输出也应放在 Git 忽略的目录内。

- `segments.jsonl` 仅含入选视频的可检索原文、毫秒区间、视频 ID 和 OCR 列表，不按入选题目的答案裁切。时间从秒按十进制四舍五入到毫秒，统一使用左闭右开区间。相邻区间仅端点相接不算重叠。
- `cases.jsonl` 保存问题和评测标签。下游仅向模型提供问题和允许的原文。[Pydantic 协议](datasets/schema.py) 中各个 `required_facts` 均须满足。每个事实的 `evidence` 是一组必需区间，`alternatives` 中任一完整组可替代它。定位题可无文字答案。显式不可答题无证据，保留上游拒答文本或空值，缺失标注的可答题单独跳过。
- `issues.jsonl` 用 `kind=case` 记录逐题跳过原因，其他类型记录来源、视频或片段问题。行号为原数组从零开始的下标。`manifest.json` 包含来源版本、输入输出哈希、分区、规则、样本 ID 和计数。未抽中的合格题单列为 `not_sampled`。
- [pilot.json](pilot.json) 固定默认 dev 样本和预期输出哈希。种子 42，按 SHA-256 排序，优先能满足题量的视频。定位任务优先候选超过 5 且有 5 个不同目标的教学视频。视频内按证据区间或题型轮流取题。抽样种子不影响视频归属。默认 TutorialVQA 3 × 5 题，LectureBench 2 × 4 题。两套任务分别报告。

## 2026-12-19 实际导入

| 数据集 | 原始问题 | 可用 train / dev / test | 全量片段 | 默认样本 |
| --- | ---: | ---: | ---: | --- |
| TutorialVQA | 6,195 | 2,133 / 275 / 211 | 405 | 15 个定位题，23 个候选片段 |
| LectureBench | 808 | 0 / 298 / 44 | 87,413 | 2 个文本题、3 个多跳题、3 个不可答题，3,008 条字幕 |

### TutorialVQA

[Colas 等，LREC 2020](https://aclanthology.org/2020.lrec-1.670/) · [固定版本](https://github.com/acolas1/TutorialVQAData/tree/bdd8118f65684a2386f470dabeac4ea7d863104a) · [数据集许可 CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。仅处理仓库发布的标注和转录，不推断 Adobe 视频或镜像的使用权。

实际 `videos.json` 的 `transcript` 为句子数组，只有 `segments` 带时间。三份问题文件的 `answer_start/end` 全部精确匹配 `sentence_indexes`，按零基且含末句提取原文，用对应 `timestamps` 的秒值，不推算逐句时间。408 个候选中 3 个重复，保留 405 个，不导入标题。此任务使用上游人工划分的候选边界，仅适合候选片段定位，存在边界先验，结果不可解释为整段视频的自由定位能力。没有独立视频时长可核验。

官方三个分区均覆盖全部 76 个视频。用固定哈希对每个视频按 train/dev/test 权重 3/1/1 在已有分区中选一个，只保留原属该分区的题，不移动题目。没有上游题号，采用去掉首尾空白的题干哈希并加数据源、视频和分区前缀。跳过跨分区 3,473 条、重复 73 条、同题不同范围冲突 24 条、空题 2 条及抽查发现的 4 条。相同句子范围对应的不同时间支持替代证据。

### LectureBench

[Faridnia，LectureBench 2026](https://github.com/NassimF/VQA-Benchmark/tree/213fc3c56c678d84c33e5b438e136959e6fcea0c) · [数据集声明 CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。使用 `data/benchmark/benchmark_v1.json`、`data/raw/metadata.json` 和 60 份 `data/transcripts/<video_id>.json`，未读取帧或视频。字幕标记为 YouTube 自动字幕。上游列出 [MIT OCW](https://ocw.mit.edu/pages/privacy-and-terms-of-use/) 和 NYU 等来源。Stanford SEE 在 README 标为 BY-NC-SA 3.0，元数据写 4.0，存在冲突。课程、字幕和第三方素材的独立授权尚未逐项确认，勿据此分发或商用。

v1.0 内部清单声明 810 条，实际 `qa_pairs` 为 808 条。无官方分区，按固定视频哈希以 4/1 权重划 dev/test。保留 `qa_id` 与上游 `reviewed_by`，标注来源为模型。按当前 `ground_truth_spans` 的 hop 分开保留证据，使用秒值，按 [上游区间长度计算](https://github.com/NassimF/VQA-Benchmark/blob/213fc3c56c678d84c33e5b438e136959e6fcea0c/src/evaluator.py) 不给终点额外加一。42 份字幕超过元数据的标称时长，记录警告，以最后一条字幕的结束时间作为可检索上界。跳过视觉依赖 454 条、证据越界 10 条和抽查发现证据不全的 2 条。原始视频实际时长尚未核实。

### 原文抽查与待办

默认样本中，TutorialVQA 14643 的 PDF 保存步骤对应 [76270, 102920) 毫秒，19196 的套索减选对应 [215240, 233520) 毫秒。LectureBench 的 mit_6042_lec04_q025 两处字幕分别涉及整除定义与初始状态，mit_6046_lec16_q026 的两段原文涉及证明步骤与历史背景，自动字幕有术语误识别。

[排除表](exclusions.json) 记录本次模型抽查的 6 个问题 ID 和原因，包含非问题、错位、范围不符和文本支撑不足。未改写原标注。模型抽查不能替代人工复核，`human_reviewed=null` 表示状态未知。尤其需要人工核查多跳覆盖和不可答题的整课上下文。

## Step 9.2 · 固定 23 题检索评测

在 `apps/api` 运行 `python -m benchmarks.cli run --suite retrieval`。先核对 [pilot.json](pilot.json) 中的片段、题目 SHA-256 和 ID。若更换过种子，先用默认参数重新准备两套数据。输出到 `benchmarks/data/runs/retrieval/`，可用 `--output` 指定其他目录。相同路径会覆盖上次结果。

- `summary.json` 保存数据集和题型汇总、代码与数据哈希、参数、模型调用和平均检索耗时。
- `results.jsonl` 共 46 行，每题每种方法一行。含排名、分数、时间、来源、检索过程、每段证据匹配名次和最高可达 tIoU。排名取最终返回顺序，MMR 调整后分数可能不单调。
- `failures.jsonl` 汇集首位未命中但后续命中、候选窗口限制、排序漏检及不可答题返回非空的记录。同一题可有多个标签。

**运行范围**　每题只在所属视频内检索。输入为问题和该视频的原始片段。TutorialVQA 沿用 6、6、11 个候选区间，同起点的嵌套片段使用独立内部键，评分前恢复真实区间。LectureBench 按生产管线 `merge_to_segments` 归并为 81、86 个不重叠的 60 秒窗口，尾窗按最后字幕截断。两种方法使用相同片段。

**比较方法**　BM25 使用项目的 `LexicalIndex`，包含短语加分。FrameProof 本地模式调用 `HybridRetrievalService._score_segments`，使用片段与 5 分钟抽取摘要的词法检索、本地问题拆分、RRF、局部重排和 MMR。无数据库连接、向量或 LLM。耗时含每题构建词法索引和排序，不含预先分段、摘要准备、评分、网络或数据库读写。

**计分**　仅对可答题逐题计算，再在数据集或题型内取平均。tIoU 等于交集时长除以并集时长，含阈值。预测和标准区间一对一匹配，优先保留靠前命中。同一事实的替代组取覆盖率最高的完整方案，并列时取 nDCG 更高者。多跳按证据段数计算召回，`complete@5` 要求全部找齐。Precision@5 固定除以 5，MRR 截断到 5，nDCG 使用二元相关性。重复率统计可匹配但未新增覆盖的返回数占比。`oracle_recall@5` 用全部候选求最多可匹配的 5 段。不可答题只统计空检索比例，不能推断最终 Agent 的拒答表现。

### 2026-12-19 完整检索实测

从 `apps/api` 运行 `python -m benchmarks.cli run --suite retrieval --full`。需要本机 Docker 中已有 `pgvector/pgvector:pg17` 镜像，以及项目配置的 LLM 密钥、支持 1024 维输出的向量模型和至少两个查询槽位。会将公开问题、摘要和候选原文节选发送给配置的模型服务，产生 API 用量。不会发送参考答案、正确区间或评分结果。临时容器仅绑定本机的随机端口，独立于业务库，结束时停止并移除。

BM25 在内存中运行。完整配置预建与交互检索相同的 5 分钟抽取摘要和向量，逐题调用 `HybridRetrievalService.search_evidence`。向量检索在摘要窗口上执行，随后与片段、摘要词法结果融合，经过模型精排和 MMR 返回片段。单题延迟含数据库、网络和重试，不含预建索引和排队等待。并发上限 3，模型单次超时在评测进程中调至至少 60 秒。未更改应用默认超时。

默认输出目录为 `benchmarks/data/runs/retrieval-full/`。若检测到改写缺失、向量查询未覆盖全部查询、无向量命中、精排回退或其他降级，自动重试一次。若仍有未完成题，保留诊断文件并返回非零退出码。此时汇总包含回退结果，需核对每组的 `incomplete`。

| 数据集 | tIoU | 方法 | Recall@1 | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | 全部命中@5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TutorialVQA | 0.3、0.5 | BM25 | 60% | 100% | 20% | 0.780 | 0.836 | 100% |
| TutorialVQA | 0.3、0.5 | 完整 | 86.7% | 93.3% | 18.7% | 0.900 | 0.909 | 93.3% |
| LectureBench | 0.3 | BM25 | 40% | 70% | 24% | 0.650 | 0.628 | 60% |
| LectureBench | 0.3 | 完整 | 30% | 90% | 28% | 0.640 | 0.679 | 80% |
| LectureBench | 0.5 | BM25 | 10% | 30% | 12% | 0.300 | 0.228 | 0% |
| LectureBench | 0.5 | 完整 | 20% | 50% | 16% | 0.390 | 0.378 | 20% |

本次用 BAAI/bge-m3 与 deepseek-ai/DeepSeek-V3.2。首轮 22 题完整，1 道套索工具题精排校验失败。只对该题以相同模型和提示词另行补跑，累计第 4 次得到完整排列。采用首次通过流程校验的结果，未根据得分选择重试。合并验收记录在本机 `benchmarks/data/runs/retrieval-full-verified/`，保留首轮和补跑文件的校验和。23 题最终均返回 2 个改写、执行 3 路查询向量搜索并通过模型精排。含建库和重试共 118 次向量请求、52 次聊天请求，合计 35,023 Token，未核算账单费用。单题延迟中位数为 BM25 0.45 毫秒，完整配置 5.38 秒。

短教程多了 4 道首位命中，但一题关于链接智能对象的标准证据从首位掉出前五。长课在严格阈值下的提升来自 mit_6046_lec16_q028，原本漏掉的 3SAT 定义片段升至首位。3 道多跳题的平均 Recall@5 持平，3 道不可答题两组均有返回。仅做了一轮小样本对比，无法单独归因于某个模块。

### 2026-12-19 离线首轮实测

| 数据集 | tIoU | 方法 | Recall@1 | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | 全部命中@5 | 召回上限@5 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TutorialVQA | 0.3、0.5 | BM25 | 60% | 100% | 20% | 0.780 | 0.836 | 100% | 100% |
| TutorialVQA | 0.3、0.5 | FrameProof 本地 | 60% | 100% | 20% | 0.758 | 0.819 | 100% | 100% |
| LectureBench | 0.3 | BM25 | 40% | 70% | 24% | 0.650 | 0.628 | 60% | 100% |
| LectureBench | 0.3 | FrameProof 本地 | 40% | 70% | 24% | 0.700 | 0.661 | 60% | 100% |
| LectureBench | 0.5 | BM25 | 10% | 30% | 12% | 0.300 | 0.228 | 0% | 60% |
| LectureBench | 0.5 | FrameProof 本地 | 20% | 30% | 12% | 0.500 | 0.323 | 0% | 60% |

短教程 15 题中 9 题排首位。候选集小且有人工边界，Top-5 容易饱和。长课 5 道可答题含 8 段证据。在 0.5 阈值下，两种方法均找齐其中 3 段，另 3 段的最高可达 tIoU 只有 0.4，其余 2 段存在可命中窗口却未进前五。比如 mit_6042_lec04_q025 的第二段为 [1365, 1410) 秒，最佳窗口 [1380, 1440) 秒，tIoU 为 30/75。mit_6046_lec16_q028 的标准区间为 [385, 430) 秒，[360, 420) 秒可达 0.5，但两组均漏检。两组对 3 道不可答题均返回了候选。没有发生运行时降级。样本只适合调试，尚不足以判断总体优劣。
