<div align="center">

<img src="./apps/web/extension/icon128.png" width="72" height="72" alt="FrameProof">

# FrameProof

**从长视频里找到答案，点击引文回到原片。**

[体验 Demo](#体验-demo) · [本地运行](#本地运行) · [分析第一个视频](#分析第一个视频) · [工作原理](#工作原理) · [Chrome 扩展](#chrome-侧边栏扩展) · [管理后台](#管理后台) · [开发与评测](#开发与评测) · [常见问题](#常见问题)

</div>

FrameProof 是一个可以自托管的长视频分析工作台。上传课程录像、访谈或产品演示，写下你想弄清的问题。它会从**语音转写和画面文字**中检索相关片段，生成带时间戳的报告。你可以边看原片边追问，最后把报告和问答一起导出为 Markdown。

![FrameProof 工作台 Demo，展示本地视频上传、链接导入、视频库和 Agent 分析入口](./docs/screenshots/workbench.png)

上图是内置 Demo 的工作台。每张视频卡片都有「音频」「逐字稿」和「Agent」三个入口。分析真实视频时，点击报告中的时间戳会跳到对应片段的起点，默认按一分钟分段。

## 体验 Demo

只需 Node.js 和 npm。以下命令从仓库根目录运行，前端测试已在 Node.js 22.23.4 上通过。

```sh
cd apps/web
npm ci
npm run dev
```

打开 [localhost:3000/?demo](http://localhost:3000/?demo)，查看[内置课程示例](./apps/web/src/lib/demoData.ts)。在「Agent 质量诊断」中展开「结论与引文」，对照报告里的 `[01:12]`。讲师说先访问根节点，幻灯片上也写着 `Preorder: Root -> Left -> Right`。

| [分析报告 · 查看原图](./docs/screenshots/report.png) | [质量诊断 · 查看原图](./docs/screenshots/diagnostics.png) |
| --- | --- |
| ![学习复习模式下的课程笔记、自测题和时间戳证据](./docs/screenshots/report.png) | ![任务评审及每条结论对应的语音原文和画面文字](./docs/screenshots/diagnostics.png) |


Demo 使用预置报告和模拟问答，无需数据库、后端或模型密钥。它没有真实视频流。要上传文件、回放原片或生成新报告，请继续下面的设置。

## 本地运行

需要 Docker Compose、Python 3.12 或 3.13、`uv`、Node.js、npm 和 FFmpeg。请确认终端能运行 `ffmpeg -version` 和 `ffprobe -version`。Compose 默认只启动 PostgreSQL，API 和 Web 在本机运行。

### 1. 配置模型和数据库

在仓库根目录将 [`.env.example`](./.env.example) 复制为 `.env`。已有配置时跳过复制，按模板补齐缺少的变量。

```powershell
# PowerShell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

```sh
# macOS / Linux
test -f .env || cp .env.example .env
```

在 `.env` 中填写 **`ASR_API_KEY` 和 `LLM_API_KEY`**。模板使用 SiliconFlow 的接口和模型名。更换服务商时，请同时检查以下配置。

| 用途 | 配置 | 填写要点 |
| --- | --- | --- |
| 语音转写 | `ASR_BASE_URL`、`ASR_MODEL` | 填完整的转写接口地址，如以 `/v1/audio/transcriptions` 结尾的 URL。 |
| 报告与追问 | `LLM_BASE_URL`、`LLM_MODEL` | 填 OpenAI 兼容的 API 根地址，如以 `/v1` 结尾的 URL。追问需要模型支持工具调用。 |
| 向量检索 | `EMBEDDING_MODEL` | 复用 LLM 地址和密钥。当前数据库列固定为 1024 维，向量不可用时回退到关键词检索。 |
| 数据库 | `POSTGRES_*`、`DATABASE_URL` | 默认连接 `127.0.0.1:5433/frameproof`。修改用户名、密码、端口或库名时，同步更新连接串。 |
| 本地文件 | `STORAGE_DIR`、`FFMPEG_BIN`、`FFPROBE_BIN` | 默认写入仓库根目录的 `storage/`。工具未加入 PATH 时填写可执行文件路径。 |

> **数据与费用**　使用外部服务时，转写会发送音频分片，分析与检索可能发送问题、转写文本、画面文字和摘要。默认在本地执行 OCR。只有配置 `FOLLOWUP_VISION_MODEL` 并调用看图工具时，才会向视觉模型发送关键帧，每轮追问最多两张缩略图。模型调用可能产生费用，请使用有权处理的素材，勿提交 `.env`。

### 2. 启动数据库和 API

在终端一，从仓库根目录运行以下命令。首次启动和拉取新迁移后都需要执行 `alembic upgrade head`。

```sh
docker compose up -d --wait postgres
cd apps/api
uv sync
uv run alembic upgrade head
uv run uvicorn frameproof_api.main:app --reload
```

打开 [API 就绪检查](http://127.0.0.1:8000/ready)。返回以下内容说明数据库和 pgvector 可用。模型密钥需要在实际分析时验证。

```json
{"status":"ready","database":"up","pgvector":true}
```

API 默认内置 Worker，无需另开任务进程。可在 [FastAPI 接口文档](http://127.0.0.1:8000/docs) 查看请求和响应格式。

### 3. 启动工作台

如果 Demo 还在运行，去掉地址中的 `?demo` 即可。否则，在终端二从仓库根目录运行以下命令。

```sh
cd apps/web
npm ci
npm run dev
```

打开 [localhost:3000](http://localhost:3000/)，注册账号并登录。Next.js 默认将 `/api/*` 转发到 `http://127.0.0.1:8000`。如需更改后端地址，在启动 Web 的终端设置 `API_PROXY_TARGET`。

## 分析第一个视频

1. **导入素材。** 建议先选一段有清晰人声的短视频。网页支持 MP4、MOV、MKV、AVI、WebM 和 M4V，单文件上限 2 GiB，支持 5 MiB 分片续传。也可以粘贴允许下载的公开链接。
2. **写下目标。** 点击视频卡片上的「Agent」，保留「智能路由 (AUTO)」或手动选择模式，填写目标后点击「开始证据约束分析」。只需要文字或音频时，可直接选「逐字稿」或「音频」。
3. **核对出处。** 点击报告里的时间戳回放原片，或在「检索证据」中输入关键词，展开片段对照语音和画面文字。引文匹配表示能在相应片段找到原文，结论是否成立仍需结合上下文判断。
4. **补充与导出。** 可以继续追问，例如“第二个方案的限制是什么？”也可以修改分析计划，点击「提交修订重跑」。在「历史报告」中可回看旧版本，点击「导出 .md」可保存当前报告和追问。

| 模式 | 可以直接使用的分析目标 |
| --- | --- |
| 学习复习 | 按讲解顺序整理知识点，列出两个容易混淆的概念，再出 3 道附答案和出处的自测题。 |
| 通用分析 | 汇总会议中已确定的事项，逐项标注负责人、截止日期和发言出处。没提到的字段留空。 |
| 内容审查 | 找出所有性能提升的说法，对照画面中的测试数据，标明哪些缺少基线或测试条件。 |
| 内容创作 | 挑出 3 段适合做短片的演示，为每段写一句开场白，并标明原片位置。 |

## 工作原理

```mermaid
flowchart LR
    V[视频] --> A[音频转写 ASR]
    V --> O[抽帧去重与 OCR]
    A --> S[按时间对齐的原文]
    O --> S
    S --> R[证据检索]
    S -. 按需生成 .-> I[窗口摘要与章节]
    I --> R
    R --> G[规划与生成]
    G --> C[评审与引文核验]
    S --> C
    C --> D[可回放的报告]
```

- **定位**　短视频原文能放入上下文时可直接分析。长视频按需生成五分钟摘要和章节，以 BM25 和 pgvector 混合检索，再对候选原文排序、去重。
- **核验**　摘要用于导航，报告引文来自原始 ASR 或 OCR 片段。服务端按证据编号取回原文、来源和时间，检查引文与结论。证据不足时可补检或修订，默认最多两轮。
- **恢复**　FastAPI 内嵌 Worker 通过 PostgreSQL 的 `SKIP LOCKED` 领取任务，利用 `LISTEN/NOTIFY` 和 SSE 推送进度。关闭报告面板不会中止任务，刷新后工作台会尝试恢复正在运行的分析。

详见[分析与检索指南](./docs/analysis.md)，包括索引缓存、精排策略、追问工具、诊断指标和任务恢复参数。

## Chrome 侧边栏扩展

在 Chrome 116 及以上版本中，可以边看视频边使用 FrameProof。扩展直接连接本机 FastAPI（`http://127.0.0.1:8000`）。按[本地运行](#本地运行)的前两步配置模型并启动数据库和 API。只有使用“网页工作台”链接才需要启动 Next.js。

1. 在 `apps/web` 下运行 `npm ci` 和 `npm run build:chrome`。已经有构建产物时可跳过。
2. 打开 `chrome://extensions/`，开启“开发者模式”，点击“加载已解压的扩展程序”，选择 `apps/web/dist/chrome`。更新代码后重新构建，并在扩展管理页点击重新加载。
3. 在 YouTube 或 B 站视频页点击工具栏中的 FrameProof 图标。首次在侧边栏单独登录，使用已有账号即可。检查自动填入的链接，或粘贴允许下载的公开链接。B 站链接会保留分 P 参数。
4. 点击“导入视频”，入库后选择模式、填写目标，点击“开始分析”。可以关闭侧边栏，重新打开时会恢复该账号最近选中的任务。“换视频”会清除当前任务的快捷入口，已提交的后台任务仍会运行。
5. 在报告下方继续提问。点击时间戳时，请让原视频标签页处于前台。切换页面后如无法读取或定位，请在目标标签页再次点击工具栏图标。跳转适用于顶层页面中已加载的 HTML5 视频，跨域内嵌播放器可能无法定位。

扩展源码位于 [apps/web/extension](./apps/web/extension)。扩展使用 `activeTab` 临时读取当前标签页，点时间戳时通过 `scripting` 检查页面并设置播放位置。它不会向后端发送视频站点的登录 Cookie。导入使用服务端 yt-dlp，受平台访问限制和网络环境影响。扩展在自己的本地存储中保留登录会话和任务 ID。视频处理、模型调用和相关费用与网页端相同。

## 管理后台

> [!NOTE]
> 下图和操作说明来自本地开发版本。使用前请确认你的版本包含 `0008_admin` 和 `0009_job_attempts` 迁移以及 `apps/web/src/app/admin` 页面。

工作台和[管理后台](http://localhost:3000/admin)共用账号和会话。已有管理员可直接登录。

![FrameProof 管理后台的系统监控页，展示 API 请求延迟、Worker 状态、任务队列和近 24 小时执行统计](./docs/screenshots/admin-monitoring.png)

上图来自本地测试环境。管理员可在「系统监控」查看服务状态和排队情况，再到「任务中心」检查单次执行的耗时和错误。

首次启用时，先在工作台注册一个由你控制的账号。确认当前 `DATABASE_URL` 指向目标库，然后在 `apps/api` 执行以下命令，将 `YOUR_USERNAME` 替换为该账号的用户名。

```powershell
uv run python -m frameproof_api.bootstrap_admin YOUR_USERNAME
```

初始化仅在库中没有管理员时可用，会撤销该账号的所有会话并留下审计记录。重新登录后，工作台顶栏会显示「管理后台」。后续管理员由在任管理员在「用户管理」中设置。

<details>
<summary>用户管理与操作审计</summary>

- 「账号总览」显示总用户数、未停用的管理员数、未过期会话数及最近操作。一个用户可以同时拥有多个会话。
- 「用户管理」支持按用户名、昵称、角色和状态筛选。任务数和媒体大小按库中现存记录汇总。修改角色和停用会撤销已有会话。停用阻止后续登录，保留数据和已提交的任务。重新启用后需重新登录。管理员无法操作自己的账号。
- 「操作审计」支持按操作人、对象和操作类型查询。用户管理操作需填写原因，避免记录密码和令牌。首位管理员初始化、账号变更和失败任务重放均记录在此，包括业务规则拒绝的操作。

</details>

<details>
<summary>任务中心与失败任务重放</summary>

任务执行记录需要迁移 `0009_job_attempts`。使用管理员账号打开[任务中心](http://localhost:3000/admin?view=jobs)。

- 任务列表包含视频分析、计划修订、语音转写和链接导入。可按类型、状态筛选，或输入用户名、文件名、任务 ID 和媒体 ID 前缀。状态计数随搜索词和类型变化。排队中包含等待自动重试和手动重放的任务。
- Worker 每次领取任务都会创建一条执行记录。展开「详情」查看领取时间、可执行后等待时长、阶段变化及错误。「本轮尝试」在手动重放后归零，执行记录会保留。旧任务仅保留迁移时可确认的状态快照。删除媒体时关联任务与执行记录会一并删除。
- 失败或死信任务允许重放。确认前填写原因，系统会复用现有检查点，可能再次调用外部服务。重放结果写入操作审计，可从审计对象跳回详情。如果任务已变化或存在相同的活动任务，刷新后再检查。
- 管理接口为 `GET /api/admin/jobs`、`GET /api/admin/jobs/{id}` 和 `POST /api/admin/jobs/{id}/replay`。重放请求需包含最新的 `sequence` 和 `reason`。原有失败任务接口保留兼容性。追踪上下文与 Trace ID 字段预留给后续 OpenTelemetry 集成。

</details>

<details>
<summary>实时监控与可选的 Prometheus、Grafana 面板</summary>

管理员可打开[系统监控](http://localhost:3000/admin?view=monitoring)。日常开发只需启动原有服务。默认关闭时 `/metrics` 返回 404，普通 `docker compose up -d` 只会启动 PostgreSQL。

- 顶部显示本机 API、数据库和内嵌 Worker 循环状态。请求数、P95、5xx 取本进程近 5 分钟内最近 10,000 条非 SSE 请求，重启后重新采样。健康探针、监控页轮询及指标抓取不计入，SSE 单独统计活跃连接。
- 队列数据来自 PostgreSQL。可领取数和最长等待只计算已到执行时间的任务。24 小时统计按执行结束时间汇总，失败包含死信。重试与超时回收可能重叠。平均耗时包含重试的每次实际执行，不含排队和升级前快照。

**按需开启历史监控**

适用于 Windows Docker Desktop 和本机单进程 API（8000 端口）。在项目根目录运行以下命令，首次启动会下载镜像，并在已被 Git 忽略的 `infra/monitoring/secrets` 目录中生成本地采集凭据和 Grafana 初始密码。无需重启 API。

```powershell
uv run --project apps/api python -m frameproof_api.monitoring start
```

等候首次采集后打开 [Grafana 系统面板](http://127.0.0.1:3001/d/frameproof/system) 或 [Worker 面板](http://127.0.0.1:3001/d/fp-jobs/worker)。Grafana 独立账号为 `admin`，初始密码保存在 `infra/monitoring/secrets/grafana_password`，修改密码后以 Grafana 内设置为准。管理后台的启动和关闭按钮仅复制命令。

Prometheus 每 15 秒通过 `host.docker.internal:8000/metrics` 携带独立 Bearer 凭据采集。时间序列保留上限设为 7 天或 1 GB。面板中的速率和分位数需要多个采样点，阶段耗时在每次执行结束时写入。标签使用路由模板、任务类型、阶段和状态。不同进程不可直接累加同一数据库的队列值。

在 [Prometheus 告警页](http://127.0.0.1:9090/alerts) 查看采集失败、Worker 不可用、队列等待过久、任务失败率和 HTTP 5xx 告警。当前没有配置外部通知。Prometheus 查询端口没有额外登录，两个容器只映射到本机回环地址。不要将这些端口直接发布到公网。

**关闭历史监控**，保留面板与历史数据卷

```powershell
uv run --project apps/api python -m frameproof_api.monitoring stop
```

</details>

## 开发与评测

| 目录 | 内容 |
| --- | --- |
| [apps/web](./apps/web) | Next.js 15、React 19、TypeScript 和 Tailwind CSS 工作台，含评测中心与扩展。 |
| [apps/api/src/frameproof_api](./apps/api/src/frameproof_api) | FastAPI 路由、SQLAlchemy 模型、视频处理、分析任务和 Worker。 |
| [apps/api/alembic](./apps/api/alembic) | PostgreSQL 17 与 pgvector 的迁移脚本。新库由 Alembic 初始化，[schema.sql](./db/schema.sql) 供查阅。 |
| [apps/api/benchmarks](./apps/api/benchmarks) | TutorialVQA 和 LectureBench 数据准备、检索评测、消融实验与报告。 |
| `infra/monitoring` | 开发版本的 Prometheus 采集与告警规则、Grafana 面板。 |

### 本地检查

前端依赖安装后，在 `apps/web` 运行类型检查和单元测试。

```sh
npm run typecheck
npm test
```

在 `apps/api` 运行评测模块的离线测试，无需业务数据库或模型密钥。依赖本地评测数据的用例会在数据缺失时跳过。

```sh
uv run python -m pytest -q --noconftest benchmarks/tests
```

> [!WARNING]
> **运行 API 测试前必须切换到独立测试库。** [测试夹具](./apps/api/tests/conftest.py)在每个测试前都会清空应用表，包括用户、媒体和任务记录。在单独的终端将 `DATABASE_URL` 指向已创建的 PostgreSQL + pgvector 测试库，确认库名后，进入 `apps/api` 依次执行 `uv run alembic upgrade head` 和 `uv run pytest tests`。

### 检索评测

按[评测指南](./apps/api/benchmarks/README.md)准备数据和运行实验。可在本机[评测任务页](http://localhost:3000/benchmark/jobs)选择数据集、样本规模和检索方法，在[评测中心](http://localhost:3000/benchmark)查看结果。首次使用时，`apps/api/benchmarks/data/runs/` 下还没有报告，页面会提示准备数据。在线评测会产生模型调用费用。

## 常见问题

| 现象 | 排查方法 |
| --- | --- |
| `/health` 正常，但 `/ready` 返回 503 | `/health` 只检查 API 进程。在仓库根目录运行 `docker compose ps`，核对 `DATABASE_URL` 和宿主机端口，再确认已执行数据库迁移。 |
| 视频一直排队 | 确认至少一个 API 进程启用了 `WORKER_ENABLED=true`。多个进程使用同一数据库时，也要共享 `STORAGE_DIR`。 |
| 上传成功，但语音转写失败 | 检查 FFmpeg、音轨、`ASR_API_KEY` 和完整转写地址。服务商限流时可调低 `ASR_CONCURRENCY`，修改 `.env` 后重启 API。 |
| 服务商没有 `/rerank` 接口 | 设置 `RETRIEVAL_STRATEGY=full` 使用语言模型精排，或用 `RETRIEVAL_USE_LLM=false` 关闭检索中的模型改写和精排。后者仍可能调用向量接口。 |
| 公开链接导入失败 | 服务端通过 yt-dlp 下载视频，无法使用浏览器的登录状态。确认链接可公开访问，或上传有权使用的本地文件。 |

