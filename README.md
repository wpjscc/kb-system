# kb-system

独立的知识库问答系统：Python + FastAPI 后端 + 单页前端 + 后台索引 worker，`docker compose` 一键起（应用 + qdrant），嵌入与聊天模型走宿主机上的 ollama（也可切 deepseek）。

> **命名说明**：本项目的 `kb` 都是 **knowledge base（知识库）** 的缩写——仓库名 `kb-system`、compose 服务与容器 `kb` / `kb-system-kb`、容器内的知识库根目录 `/kb`（宿主 `./docs`）、元数据库 `/data/kb.sqlite` 及其 `kb_paths` / `kb_files` 表、接口 `/api/kbs`，以及 Qdrant 集合名 `kb_<sha1(path) 前 12 位>`。与存储单位 KB（千字节）无关。

- 一个「知识库」是一条**条目**（名称 + 仓库 `docs/` 下一个子目录的路径）；**向量数据按路径存**：指向同一路径的多个知识库共用同一个 Qdrant 集合、同一份 manifest 与同步状态。
- 资料可以直接在页面上传（或 curl 上传，`.zip` 自动解压），自动索引，然后在页面上提问，答案流式输出并带引用（文件 + 行号 / 页 / 段落号 + 片段）。
- 页面上还能浏览库里的文档树、预览原文（md 渲染、文本/代码行号、PDF 按页文本、docx 段落）、库内搜索，问答引用可点回原文并高亮，也能在页面上删除文档。
- 无登录鉴权，只适合在内网或本机跑。

---

## 一、架构与工作原理

```text
               浏览器（http://localhost:8120）
                       │
                       ▼
   ┌─────────────────────────────────────────────┐
   │  容器 kb-system-kb（镜像 kb-system-app:local）  │
   │   uvicorn app.main:app --port 8120（host 网络）    │
   │   ├─ API：/api/health、/api/kb-paths、/api/kbs*、/api/chat │
   │   ├─ 前端：web/index.html（单页）                  │
   │   └─ 索引 worker：按路径排队，启动时 + 每 60s + 手动 resync │
   │        数据：/data/kb.sqlite（命名卷 kb_data）       │
   │        文档：/kb ← 宿主 ./docs（可写挂载）            │
   └─────────────┬───────────────────────┬───────────┘
                 │ 宿主回环 127.0.0.1:6334    │ 127.0.0.1:11434
                 ▼                           ▼
   ┌───────────────────────────┐    ┌──────────────────────┐
   │ 容器 kb-system-qdrant       │    │ 宿主机 ollama         │
   │ qdrant/qdrant:v1.12.4      │    │ · nomic-embed-text   │
   │ 只回环 127.0.0.1:6334 → 6333      │    │   嵌入（768 维，必需）  │
   │ 数据：命名卷 qdrant_data       │    │ · qwen2.5:7b（聊天，默认） │
   └───────────────────────────┘    └──────────────────────┘
```

| 服务 | 作用 | 宿主端口 |
| --- | --- | --- |
| `kb` | 应用：API + 前端 + 索引 worker（host 网络） | `8120` |
| `qdrant` | 向量库 | 只发布到宿主回环 `127.0.0.1:6334`（→ 容器 6333） |

工作原理三步：

1. **索引**：扫描知识库路径（`/kb/...`）下支持的文件 → 抽取文本（md/txt/代码、PDF 文本层、docx）→ 按行滑窗切块（默认 1000 字符、重叠约 100）→ `nomic-embed-text` 嵌入（文档加 `search_document: ` 前缀，768 维）→ 写入**该路径**的 Qdrant 集合 `kb_<sha1(path) 前 12 位>`（dense 768 维 Cosine + sparse BM25，词 id 用 crc32）。集合名只由路径决定：**同一路径恒定、不同路径不同**，所以指向同一路径的多个知识库共用同一个集合、同一份向量数据，不会重复索引。
2. **混合检索**：提问先嵌入（查询加 `search_query: ` 前缀）→ dense 向量检索与 BM25 关键词检索各取候选 → 各自 min-max 归一化 → 默认按 向量 0.7 / 关键词 0.3 加权合并（`VECTOR_WEIGHT` 可改）→ 取 top_k。
3. **问答**：把 top_k 块拼成带编号的「参考资料」上下文 → 送聊天模型流式生成 → SSE 吐出 `delta`，最后给 `citations`（文件 + 行号 / 页 / 段落号 + score + 片段）。

增量同步：sqlite 的 `kb_files`（manifest，**按路径**存）记每个文件的 `mtime` / `size` / 块数，没变的文件不重读不重嵌；改过的只重嵌它；目录里消失的文件把它的点在 Qdrant 删掉。同步状态（`status` / `files` / `chunks` / `progress`）与集合名也存在按路径主键的 `kb_paths` 表上，指向同一路径的知识库读的是同一行。

---

## 二、前置：准备 ollama

ollama 跑在**宿主机**上，kb 容器用 host 网络，直接通过 `127.0.0.1:11434` 访问，所以 **ollama 保持默认只监听 `127.0.0.1` 就行，不需要（也不应该）配成 `0.0.0.0`**：ollama 没有任何鉴权，监听 `0.0.0.0` 会把模型接口开放给宿主机所有网卡（局域网、VPN、所有 docker 网桥）。

1. 安装（官方脚本）：

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

2. 确认 ollama 只监听 `127.0.0.1:11434`（装完默认就是这样，不用改配置）：

```bash
ss -lntp | grep 11434                     # 期望看到 127.0.0.1:11434，不应是 0.0.0.0 或 *
curl -s http://127.0.0.1:11434/api/tags   # 能返回 JSON 即 OK
```

如果之前按旧版文档把 `OLLAMA_HOST=0.0.0.0:11434` 写进过 systemd（`/etc/systemd/system/ollama.service.d/listen.conf` 这类覆盖文件），删掉它或改回 `127.0.0.1:11434`，再 `systemctl daemon-reload && systemctl restart ollama`；确认 `ss -lntp | grep 11434` 只剩 `127.0.0.1:11434`。

3. 拉模型：

```bash
ollama pull nomic-embed-text   # 嵌入，必需（768 维）
ollama pull qwen2.5:7b         # 聊天，默认
ollama list                    # 确认两个模型都在
```

---

## 三、启动与停止

前置：本机有 docker / docker compose，且上面 ollama 已就绪。

```bash
cd kb-system
cp .env.example .env            # 可选：不改配置的话不建 .env 也行，compose 里自带同样的默认值
docker compose up -d --build
docker compose ps               # kb 与 qdrant 两个服务都应 running
curl -s -w '\n%{http_code}\n' http://localhost:8120/api/health
```

健康检查返回：

```json
{"ok":true,"qdrant":true,"ollama":true}
```

`qdrant` / `ollama` 字段为 `false` 表示对应依赖不可达（接口仍返回 200，用来看是 `docker compose ps` 还是宿主 ollama 出了问题）。

浏览器打开：<http://localhost:8120>。页面是三栏布局（窄屏 ≤ 860px 自动堆叠成单栏，390px 宽不出现横向滚动）：

- **左栏「知识库列表 + 新建 + 上传」**：新建表单（只填「名称」，路径下拉可选：默认自动建目录，已有目录标出占用者，选中后提示与占用它的知识库共用同一份向量库）；知识库列表（名称、状态、进度、文件数/块数、共用向量库标记、重新扫描与删除）；上传面板（点中一个库后显示「上传到：「名称」（#id · 路径）」，拖文件到虚线区或点选择框，再点「开始上传」，上传中显示「上传中… 正在提交 n 个文件（大小）」，成败都有中文提示，失败展示后端返回的 `detail`）；
- **中栏「文档浏览器」**：库内搜索框 + 文档树（目录可折叠，每项显示大小、是否已索引、块数）+ 预览区（md 渲染、文本/代码行号、PDF 按页文本、docx 段落；顶部有路径、大小、修改时间、已索引块数、「打开原文件」与「删除本文档」）；
- **右栏「问答」**：选一个 ready 的库再提问，答案流式渲染，引用可点击 → 中栏打开对应文档并高亮到行 / 页 / 段。

空状态与反馈：没有知识库、未选中知识库、选中的库里没有文档时，左 / 中 / 右三栏各自给下一步引导（「① 新建 → ② 上传 → ③ 等 ready 后问答」）；把文件拖到上传区时有高亮反馈（虚线变实线、蓝底、阴影、文字加粗）；上传成功后结果里的文件名可点，点开就是预览。

停止：

```bash
docker compose stop      # 停服务，容器与数据都在
docker compose down      # 删容器，命名卷（kb_data / qdrant_data）保留，数据不丢
docker compose up -d --build   # 重新起，之前的库与索引状态仍在，不用重索引
```

改了 `.env` 里的环境变量后要 `docker compose up -d` 重建容器才生效。

---

## 四、docs 目录与 `/kb`

- 仓库里的 `./docs` 由 compose **可写**挂载到容器内的 `/kb`（可写是为了按名字自动建目录与页面上传），除此之外不挂任何宿主目录。
- 写入都限制在 `/kb` 之下、且只写进该知识库自己的目录：自动建目录落在 `/kb/<名字>`，上传写到该库的 `path` 目录下，写入前都会复核 realpath 仍在 `/kb` 内（挡符号链接越界）。
- **路径守卫**：接口里的 `path` 必须是 `/kb` 之下**已存在**的子目录，例如宿主 `docs/samples` → `/kb/samples`。越界一律 400 并带中文原因：空路径、相对路径、`/etc`、`/kb/../etc`、不存在的目录、指向 `/kb` 外的符号链接、`/kb` 根目录本身。
- `GET /api/kb-paths` 列出 `/kb` 下所有可用子目录（跳过隐藏目录与解析后跑出 `/kb` 的目录），每项带 `in_use_by`（`[{id,name}]`，被哪些知识库占用；未占用是 `[]`）。页面的路径下拉就是读它。
- `docs/samples` 是**内置示例库**（md + pdf + docx 各一份，正文含「蓝莓协议」），方便一装上就能试问答；不需要可以直接删掉目录（同时在页面里删掉对应知识库）。

---

## 五、新建知识库与上传文档

### 新建知识库：只填名字（路径可留空）

页面上方新建表单只需要填「名称」，路径下拉保持默认的「自动创建新目录（留空）」，点「创建并索引」：

- 名字 `产品手册` → 自动在 `/kb` 下建目录（宿主 `docs/产品手册`），返回的 `path` 是 `/kb/产品手册`；
- 目录名由名字净化而来：`/ \ : * ? " < > |`、控制字符、连续的点换成 `-`，保留中文，最长 64 字符，清空后回退成 `kb`；
- 重名自动加后缀：同名再建得到 `产品手册-2`、`产品手册-3`…（最多到 `-999`）；
- 名字里带 `../..` 之类也逃不出 `/kb`（`/` 被换成 `-`，建完目录还会再过一遍路径守卫）。

也可以直接调接口：

```bash
curl -s -w '\n%{http_code}\n' -X POST http://127.0.0.1:8120/api/kbs \
  -H 'Content-Type: application/json' -d '{"name":"产品手册"}'
```

返回 201，`path` 是新建的目录；`name` 为空 → 400「名称不能为空」。

### 选 `/kb` 下已有目录：同路径 = 共用同一份向量库

路径下拉里列出的是 `GET /api/kb-paths` 的 `/kb` 下已有目录，被占用的会标出占用者；也可以 curl 传 `path`：

```bash
curl -s -X POST http://127.0.0.1:8120/api/kbs \
  -H 'Content-Type: application/json' -d '{"name":"产品手册副本","path":"/kb/产品手册"}'
```

- 传 `path` 走路径守卫：必须是 `/kb` 之下**已存在**的子目录（多级子目录也认，如 `docs/a/b/` → `/kb/a/b`）；`/etc`、`/kb/../etc`、不存在的目录、`/kb` 根目录本身 → 400 中文原因。
- **指向同一路径的多个知识库共用同一份向量数据**：同一个 Qdrant 集合（`kb_<sha1(path) 前 12 位>`）、同一份 manifest（`kb_files`）与同步状态（`kb_paths` 里一行，`status`/`files`/`chunks`/`progress` 完全一致），不会重复索引、点数不翻倍。
- 页面上同一路径有多个知识库时会显示 `共用向量库（N）` 徽标和「与 xxx 共用同一份向量库（同一路径 …）」提示；路径下拉也会标「已被 xxx 使用」，选中后表单给出共用提示。
- 新建或指向某个路径都会排队同步一次：该路径还没索引过就走 `pending` → `syncing` → `ready`；已 `ready` 的路径靠 manifest 跳过未变文件（`embed_calls=0`）。

### 删除知识库

- 只删这条知识库条目（页面上的「删除」或 `DELETE /api/kbs/{id}`），返回 `{"ok":true,"id":..}`。
- 该路径**还有其它知识库引用**时不删数据：collection、manifest、状态行都保留，其它知识库照常 `ready` 与检索。
- 该路径**最后一个引用**删掉时才清该路径的 Qdrant 集合、`kb_files` manifest 与 `kb_paths` 状态行；**磁盘上的文档文件不删**（要删文件请到宿主 `docs/` 手动删）。

### 支持的文件与跳过规则

| 类型 | 扩展名 | 抽取方式 | 引用定位 |
| --- | --- | --- | --- |
| 文本类 | `.md .markdown .txt .rst .json .yml .yaml .toml .ini .conf .csv .xml .sql`、代码 `.php .py .js .jsx .ts .tsx .vue .css .scss .less .html .htm .sh .bash .zsh .go .java .rb .c .h .cpp .hpp .rs .kt .swift` | utf-8（失败回退 gb18030）按行读 | `line_start` / `line_end` |
| PDF | `.pdf` | pypdf 按页抽文本层（最多 2000 页） | `page` |
| Word | `.docx` | python-docx 按段落 + 表格行 | `para_start` / `para_end` |

会跳过的：

- 不在白名单的扩展名（如 `.doc`、`.zip`、`.png`）；
- 隐藏文件与隐藏目录（`.` 开头）、锁文件（`package-lock.json`、`composer.lock`、`yarn.lock`、`pnpm-lock.yaml`）；
- 排除目录：`.git .hg .svn .idea .vscode .cache .pytest_cache .mypy_cache .tox .next .nuxt .venv venv node_modules storage dist build out target __pycache__ vendor site-packages`；
- 符号链接（不跟随）；
- 空文件、大于 5MB 的文件（`MAX_FILE_BYTES` 可改）；
- 内容判为二进制的文件（含 NUL 等控制字符）。

### 上传文档与 zip 自动解压（`POST /api/kbs/{id}/upload`）

页面操作：在知识库列表里点中一个知识库 → 上传面板顶部显示「上传到：「名称」（#id · 路径）」（共用向量库的库会多一句提示）→ 点选择框选文件（可多选）或把文件拖到虚线区域 → 点「开始上传」。结果区逐个列出落盘位置 / 解压出的文件，出错时用中文显示后端返回的 `detail`；上传完该库状态自动回到 `pending` → `syncing` → `ready`。

接口：`multipart/form-data`，字段名 `files`（可多个）。

```bash
curl -s -X POST http://localhost:8120/api/kbs/1/upload -F 'files=@hello.md' -F 'files=@docs.zip'
```

- 目标目录就是该知识库的 `path`（`/kb/...`），写入前过路径守卫并复核 realpath 仍在 `/kb` 内，只写该库自己的目录；上传不会改知识库的 `path`。
- 普通文件：只取文件名 basename（去掉目录部分与非法字符）写到 `path` 目录下；同名文件直接覆盖，结果里 `overwritten: true`。
- `.zip`：先遍历全部条目做预检，再按包里的相对目录结构解压（目录项跳过、zip 包本身不留在目录里）：
  - **防 zip slip**：任何绝对路径、带盘符或含 `..` 的条目 → 整包拒绝（400，`detail` 里写清是哪个条目），一个字节都不写；目标路径经符号链接解析后越出知识库目录、或目标本身是符号链接同样整包拒绝；
  - **限制**：单文件 `UPLOAD_MAX_BYTES`（默认 50MB）、包内文件数 `UNZIP_MAX_FILES`（默认 1000）、解压后总字节 `UNZIP_MAX_BYTES`（默认 200MB），超限 413 且整包不写；
  - **损坏 / 不是 zip 的 `.zip`** → 400「压缩包无法读取：不是有效的 zip」；
  - 解压中途失败会把本次写入的文件与新建的空目录回滚（覆盖过的文件不恢复旧内容）。
- 上传完成后把该路径置回 `pending` 并排队，后台 worker 自动重扫，上传的内容被索引后可检索；同一路径的其它知识库一起看到新状态与新内容。
- 返回：`{"ok","kb_id","path","total","resync","status","files":[...]}`；每个文件有 `name`、`original_name`、`bytes`、`saved_to`、`kind`（`file` / `zip`）、`overwritten`，zip 额外带 `extracted`、`files`（解压出的相对路径列表）与 `entries`。
- 上传的限制与注意点：索引仍按上面的白名单走——白名单外的扩展名（图片、`.doc`、`.zip` 等）能落盘但不进索引；**上传单文件上限 `UPLOAD_MAX_BYTES`（默认 50MB）比索引的单文件上限 `MAX_FILE_BYTES`（默认 5MB）大**，5MB~50MB 的文件能传上去但索引时会被跳过，要索引更大的文档得改 `MAX_FILE_BYTES`。

### 自动同步与状态

- 新建知识库或上传文件后自动排队索引；之后后台 worker 每 60 秒（`INDEX_INTERVAL_SECONDS`）把现有路径重扫一遍；也可以点库上的「重新扫描」或调 `POST /api/kbs/{id}/resync` 立刻排一次。同步是**按路径**排队与记状态的（同一路径只扫一份，状态行在 `kb_paths` 上），所以指向同一路径的知识库状态、进度一致。
- 重扫是增量的：没变的文件不重嵌（进度里 `files_unchanged`、`embed_calls=0`）。
- 状态含义：

| 状态 | 含义 |
| --- | --- |
| `pending` | 已排队，等 worker 处理（新建、resync 或刚重启时） |
| `syncing` | 正在索引，`progress` 里有 `phase`、`files_total/files_done`、`chunks_total/chunks_done`、`files_changed/removed/unchanged/skipped`、`embed_calls`、`points`；此状态下提问会得到 409 |
| `ready` | 索引完成，可检索与问答 |
| `failed` | 同步出错，`last_error` 写原因（如目录被删「知识库目录不存在」、ollama 不可达），修好后点重扫即可 |

### 浏览文档、预览与删除文档（中栏「文档浏览器」）

选中左栏一个知识库后，中栏会列出它的文档树与预览：

- **文档树**：按目录层级排列，目录可点开 / 折叠（`▸` / `▾`，目录名后带「n 个文件」），每项显示文件名、大小、「已索引 / 未索引 / 不支持」标记与块数（`n 块`）；隐藏文件、锁文件、排除目录（`.git`、`node_modules`、`__pycache__` 等，同第五节）不列；不在白名单的文件也会列出来并标「不支持」，点开只看到提示和「打开原文件」。
- **预览**：
  - markdown（`.md` / `.markdown`）渲染成标题 / 列表 / 代码块 / 粗斜体 / 链接 / 表格 / 引用 / 分隔线；HTML 全部转义（`<script>`、`onerror` 这类不会执行），`javascript:` 链接不生成 `<a>`；
  - 文本与代码（`.txt`、`.py`、`.ts` 等）按行显示并带行号；
  - PDF 按页显示抽出的文本（「第 1 页」「第 2 页」…）；
  - docx 按段落显示并带段落号；
  - 顶部信息条显示路径、大小、修改时间、已索引块数、预览块数、类型徽标，以及「打开原文件」（新标签页打开 `GET /api/kbs/{id}/file/raw?path=`，浏览器原生渲染）和「删除本文档」（点一下后出现「确认删除该文档？」+「确认删除 / 取消」二次确认）；
  - 内容超过 `PREVIEW_MAX_BYTES`（默认 1 MB）时只显示前面一部分，顶部有「预览已截断，完整内容看原文件」提示与「预览已截断」徽标。
- **库内搜索**：中栏顶部输入关键词点「搜索」（或回车）→ `GET /api/kbs/{id}/search`，命中列表每条显示文件名、行 / 页 / 段范围、score 与片段；点任意一条 → 打开对应文档并滚动 / 高亮到该范围。没有命中时给出提示并说明隐藏了几条语义候选（可点「仍然显示」查看），点「清除」回到文档树。
- **引用跳转**：右栏问答的每条引用（文件 + 行 / 页 / 段 + score + 片段）都可点击 → 中栏打开对应文档，顶部显示「已定位并高亮：第 1-49 行 / 第 1 页 / 第 1-7 段」，正文对应块加黄色高亮。
- **删除文档**：预览顶部的「删除本文档」→ 二次确认后调 `DELETE /api/kbs/{id}/file?path=`，磁盘上删掉该文件并自动重扫（该路径回到 `pending` → `ready`，文件数与块数下降，检索不再命中它）。

---

## 六、问答

默认走 ollama：`CHAT_PROVIDER=ollama` + `CHAT_MODEL=qwen2.5:7b`。页面选库、输问题即可，答案按 SSE 流式输出，下方列出引用（文件名 + 第几行 / 第几页 / 第几段 + score + 可展开片段）。

命令行试：

```bash
curl -N -s -X POST http://127.0.0.1:8120/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"kb_id":4,"question":"蓝莓协议的试点时间和范围是什么？"}'
```

### 切 deepseek

在 `.env` 里：

```dotenv
CHAT_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-xxxx
# 可选，默认如下
# DEEPSEEK_BASE_URL=https://api.deepseek.com
# DEEPSEEK_MODEL=deepseek-chat
```

然后重建生效：

```bash
cd kb-system && docker compose up -d
```

注意：

- 嵌入仍走 ollama 的 `nomic-embed-text`（deepseek 只用于聊天生成）。
- 没配 `DEEPSEEK_API_KEY`（或全是空白）时，`/api/chat` 直接返回 HTTP 400 `{"detail":"未配置 DEEPSEEK_API_KEY：…"}`，不会向 deepseek 发请求。
- 本机只验证了请求形状单测（URL、Authorization、`stream:true`、流式 NDJSON/SSE 解析）与缺 key 报错、地址不可达报错；**带真实 key 的 deepseek 调用未在本机实测过**。

---

## 七、环境变量

全部变量都在 `.env.example` 里，带默认值与说明；compose 里都写成 `${VAR:-默认值}`。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `KB_ROOT` | `/kb` | 容器内知识库根目录（compose 把 `./docs` 可写挂到这里） |
| `DATA_DIR` | `/data` | sqlite 所在目录（命名卷 `kb_data`） |
| `QDRANT_URL` | `http://127.0.0.1:6334` | qdrant 的宿主回环地址（compose 把 qdrant 的 6333 只映射到 `127.0.0.1:6334`） |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | 宿主 ollama 地址（kb 是 host 网络，走回环；ollama 保持只监听 `127.0.0.1`） |
| `EMBED_MODEL` | `nomic-embed-text` | 嵌入模型（768 维，必需） |
| `EMBED_BATCH_SIZE` | `32` | 一次送多少块去 `/api/embed` |
| `VECTOR_WEIGHT` | `0.7` | 混合检索里向量分量权重（0~1），关键词分量 = 1 - 它 |
| `CHAT_PROVIDER` | `ollama` | `ollama` 或 `deepseek` |
| `CHAT_MODEL` | `qwen2.5:7b` | `CHAT_PROVIDER=ollama` 时的模型 |
| `DEEPSEEK_API_KEY` | 空 | 仅 `CHAT_PROVIDER=deepseek` 时需要 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容接口地址（不带 `/chat/completions`） |
| `DEEPSEEK_MODEL` | `deepseek-chat` | deepseek 模型名 |
| `INDEX_INTERVAL_SECONDS` | `60` | 后台定时重扫间隔（秒） |
| `INDEXER_ENABLED` | `1` | `1` 开 / `0` 关后台索引 worker |
| `MAX_FILE_BYTES` | `5242880` | 单文件大小上限（字节，默认 5MB） |
| `PREVIEW_MAX_BYTES` | `1048576` | 文档预览（`GET /api/kbs/{id}/file`）的单次返回上限（字节，默认 1MB），超过只返回前一部分并标 `truncated: true` |
| `UPLOAD_MAX_BYTES` | `52428800` | 上传单个文件的大小上限（字节，默认 50MB），超过返回 413 且不落盘 |
| `UNZIP_MAX_FILES` | `1000` | 上传 `.zip` 解压后的文件条目数上限，超过返回 413 且整包不写 |
| `UNZIP_MAX_BYTES` | `209715200` | 上传 `.zip` 解压后的总字节上限（默认 200MB），超过返回 413 且整包不写 |
| `CHUNK_SIZE` | `1000` | 切块目标大小（字符，下限 100） |
| `CHUNK_OVERLAP` | `100` | 相邻块重叠（字符，按整行回退） |
| `PROBE_TIMEOUT` | `2.0` | `/api/health` 探活超时（秒） |

> `UPLOAD_MAX_BYTES` / `UNZIP_MAX_FILES` / `UNZIP_MAX_BYTES` 是上传与 zip 解压的上限（见第五节「上传文档与 zip 自动解压」），`PREVIEW_MAX_BYTES` 是文档预览的返回上限（见「文档浏览与预览接口」）；改完 `.env` 要 `docker compose up -d` 重建容器才生效。

### 数据落点

| 数据 | 位置 |
| --- | --- |
| 知识库条目（`kbs`）、按路径的同步状态与集合名（`kb_paths`）、按路径的 manifest（`kb_files`） | 容器内 `/data/kb.sqlite`（命名卷 `kb_data`）；`kb.sqlite` 里就这三张表 |
| 向量数据（**按路径**一个集合，命名 `kb_<sha1(path) 前 12 位>`；同路径的多个知识库共用一个） | 命名卷 `qdrant_data` → 容器 `/qdrant/storage` |
| 文档资料 | 宿主仓库 `./docs`（容器内 `/kb`，可写；写入限 `/kb` 下该库目录） |

旧版本按条目 id 命名的集合会在服务启动时自动清理（只删形状 `^kb_\d+$` 且不在 `kb_paths` 里的集合）；旧结构 sqlite 也在启动时原地迁移成按路径的表结构，再由 worker 用新集合名重新索引。

要清空重建：`docker compose down && docker volume rm kb-system_kb_data kb-system_qdrant_data`（会丢掉全部库与索引）。

---

## 八、API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 200，`{"ok":true,"qdrant":bool,"ollama":bool}` |
| GET | `/api/kbs` | 知识库列表 `{"items":[...],"total":n}` |
| POST | `/api/kbs` | 新建 `{"name","path"?}` → 201：只传 `name` 时自动在 `/kb` 下建目录（重名加 `-2`/`-3`）；传 `path` 走守卫（`/kb` 下已存在目录）并可与已有知识库共用同一路径（同一路径=共享向量库）；名称空 → 400，非法/越界路径 → 400 |
| GET | `/api/kb-paths` | `/kb` 下可用子目录与占用情况：`{"items":[{"path","in_use_by":[{"id","name"}]}],"total":n,"root":"/kb"}`；未被占用时 `in_use_by` 为 `[]` |
| GET | `/api/kbs/{id}` | 单个知识库，不存在 404 |
| DELETE | `/api/kbs/{id}` | 删除知识库条目：该路径还有其它知识库引用时不动数据；**最后一个引用**删掉时才清该路径的 Qdrant 集合与 manifest（磁盘文件不删）→ `{"ok":true,"id":id}` |
| POST | `/api/kbs/{id}/resync` | 立刻排一次重扫，状态置回 `pending` |
| POST | `/api/kbs/{id}/upload` | `multipart/form-data`，字段名 `files`（可多个）：写进该库自己的 `path` 目录，`.zip` 自动解压，完后自动触发该路径 resync；库不存在 404、没带文件 400、zip slip / 损坏包 400、超限 413、写失败 500（都是中文 `detail`） |
| GET | `/api/kbs/{id}/files` | 列该库目录下的文件（供前端建文档树）：`{"kb_id","path","total","items":[{rel_path,name,size,mtime,supported,indexed,chunks,skipped_reason?}]}`；隐藏文件 / 排除目录 / 符号链接不列，白名单外的文件也列（`supported=false` 带 `skipped_reason`）；库不存在 404 |
| GET | `/api/kbs/{id}/file?path=rel` | 文档详情 + 预览（见下方「文档浏览与预览接口」）；路径越界 400、不存在 404、指向目录 400 |
| GET | `/api/kbs/{id}/file/raw?path=rel` | 原文件字节，`Content-Disposition: inline` 与按扩展名定的 `Content-Type`（pdf / md / docx / 文本类 / 二进制 octet-stream），支持 HEAD；越界 400、不存在 404 |
| DELETE | `/api/kbs/{id}/file?path=rel` | 删除该库目录里的单个文档并触发该路径 resync：`{"ok":true,"kb_id","file","path","resync","status"}`；路径越界 / 指向目录 / 指向库根 400、不存在 404 |
| GET | `/api/kbs/{id}/search` | 检索调试：`?q=&mode=hybrid\|keyword\|vector&top_k=`（默认 hybrid、6），返回 `hits`（`file`、`score`、`snippet`、定位字段）与 `took_ms`；库不存在 404、未 ready 409、参数非法 400、依赖不可达 502 |
| POST | `/api/chat` | 问答 SSE：`{"kb_id":..,"question":..,"top_k":6}`；`Content-Type: text/event-stream` |
| GET | `/` | 前端单页 |

知识库字段：`id`、`name`、`path`、`collection`（按路径算出的集合名，`kb_<sha1(path) 前 12 位>`）、`status`（`pending`/`syncing`/`ready`/`failed`）、`files`、`chunks`、`last_error`、`progress`、`last_indexed_at`、`created_at`、`updated_at`。其中 `status`/`files`/`chunks`/`progress` 取自该 `path` 的状态行，指向同一路径的知识库这些字段完全一致。

### 文档浏览与预览接口（`/api/kbs/{id}/files`、`/file`、`/file/raw`、`DELETE /file`）

四个接口共用同一套路径守卫：`path` 必须是知识库目录内的**相对路径**——不能以 `/` 开头、不能带盘符、不能含 `..`、realpath 解析后必须在库目录内（挡符号链接越界）、不能指向目录；越界或非法一律 400 带中文 `detail`，文件不存在 404，库（kb）不存在 404。

`GET /api/kbs/{id}/file?path=rel` 的返回体：

| 字段 | 说明 |
| --- | --- |
| `file` / `name` / `size` / `mtime` | 库内相对路径、文件名、字节数、修改时间 |
| `supported` / `indexed` / `indexed_chunks` | 是否在索引白名单里、manifest 里是否已索引、索引里该文件的块数 |
| `truncated` | 内容超过 `PREVIEW_MAX_BYTES`（默认 1048576 字节）被截断时为 `true`，这时 `chunks` 只基于返回的那部分计算 |
| `chunk_count` / `chunks` | 与索引一致的分块视图（同一套 `parsers.to_chunks` 与 `CHUNK_SIZE` / `CHUNK_OVERLAP`），每块 `{index, content}` 加定位字段 |
| `kind` | `markdown` / `code` / `text` / `pdf` / `docx` / `unsupported` |

各 `kind` 的附加字段与 `chunks` 定位字段：

| kind | 附加字段 | chunks 定位字段 |
| --- | --- | --- |
| `markdown` / `code` / `text` | `content`（原文；截断时是前缀）、`line_count` | `line_start` / `line_end`（行号，从 1 起） |
| `pdf` | `pages`（`[{page, text}]`）、`page_count` | `page` |
| `docx` | `paragraphs`（`[{index, text}]`）、`paragraph_count` | `para_start` / `para_end` |
| `unsupported` | `reason`（中文原因：不在白名单、内容像二进制、解析失败 / 加密 PDF 等），`chunks` 为空数组 | — |

`GET /api/kbs/{id}/file/raw` 的 `Content-Type`：`.pdf` → `application/pdf`，`.md` / `.markdown` → `text/markdown; charset=utf-8`，`.docx` → `application/vnd.openxmlformats-officedocument.wordprocessingml.document`，其它文本 / 代码扩展名 → `text/plain; charset=utf-8`，其余 → `application/octet-stream`；`Content-Disposition` 是 `inline`（非 ASCII 文件名走 RFC 5987 的 `filename*`）。

```bash
curl -s 'http://localhost:8120/api/kbs/4/files'
curl -s 'http://localhost:8120/api/kbs/4/file?path=blueberry-protocol.md'   # kind=markdown, content, chunks[{line_start,line_end}]
curl -s 'http://localhost:8120/api/kbs/4/file?path=blueberry-report.pdf'   # kind=pdf, pages[{page,text}], chunks[{page}]
curl -sI 'http://localhost:8120/api/kbs/4/file/raw?path=blueberry-report.pdf'  # application/pdf, inline
curl -s -X DELETE 'http://localhost:8120/api/kbs/4/file?path=notes/old.md'  # 删文档 + 触发 resync
```

### `POST /api/chat` 的 SSE 事件

每行 `data: {json}`，事件类型四种：

| type | 字段 | 说明 |
| --- | --- | --- |
| `delta` | `text` | 答案的一个分片，按顺序拼接即全文 |
| `citations` | `citations`: 数组 | 每条含 `index`、`file`、定位字段（`line_start`/`line_end` 或 `page` 或 `para_start`/`para_end`）、`score`、`snippet` |
| `error` | `message` | 生成过程中出错时的中文提示（之后仍有 `done`） |
| `done` | — | 流结束 |

正常顺序：多个 `delta` → `citations` → `done`；检索无命中时不调模型，直接 `delta`（「没在知识库里找到相关内容…」）→ `citations([])` → `done`。非流式错误：空问题 400、库不存在 404、库未 ready 409（带 `status` 与 `last_error`）、deepseek 缺 key 400、检索依赖不可达 502。

---

## 九、限制与已知取舍

- **无登录鉴权**：任何能访问 8120 的人都能建库、上传文件、删库，也能读到全部索引内容；页面上的「删除本文档」与 `DELETE /api/kbs/{id}/file` 同样没有鉴权——**内网任何能打开这个页面的人都能浏览与删除库里的文档**。只适合本机或可信内网，不要直接暴露到公网；要保护目录请只在内网跑，或自己加一层带鉴权的反向代理。
- **上传能落盘 ≠ 能索引**：`UPLOAD_MAX_BYTES`（默认 50MB）只管上传文件大小，索引仍受 `MAX_FILE_BYTES`（默认 5MB）与第五节的白名单约束；白名单外或被判为二进制的文件会留在目录里但不进索引。
- **上传不查毒、不改文件名语义**：只做路径守卫、文件名净化、zip slip 与上限校验，不可信来源的压缩包不要直接传进生产目录。
- **`.doc` 老格式不支持**：只认 `.docx`，先把 `.doc` 另存/转成 `.docx`。
- **扫描版 PDF 不 OCR**：只用 pypdf 抽文本层，没有文本层的扫描件抽不到内容（预览显示「（没有抽到 PDF 文本）」，索引时按空文本跳过）。
- **PDF 预览只显示抽出的文本**：不内嵌 PDF 渲染（不引 pdf.js 之类的前端库，保持单文件无外网依赖）；要看原版式请点预览顶部的「打开原文件」，它在浏览器新标签页原生打开 `GET /api/kbs/{id}/file/raw`（`Content-Disposition: inline`）。
- **大文件预览会截断**：内容超过 `PREVIEW_MAX_BYTES`（默认 1 MB）时 `GET /api/kbs/{id}/file` 只返回前一部分并标 `truncated: true`，页面顶部有「预览已截断，完整内容看原文件」提示；截断点落在 UTF-8 多字节字符中间时会裁掉不完整的残尾，不会回退 gb18030 把中文解成乱码。完整内容用「打开原文件」；能不能进索引另受 `MAX_FILE_BYTES`（默认 5 MB）限制。
- **只做文本嵌入**：不做图片 / 多模态，图片文件直接被跳过。
- **改动或删除文件会整体重建该路径的 Qdrant 集合**：Qdrant 1.12 的稀疏向量 `doc_freq` 统计在删点后不回收，不重建会让 BM25 分数失真、检索排序异常；所以一次同步里只要删过点就 scroll 全量点 → 删集合重建 → 回写（不重新嵌入）。代价是大库的同步耗时随全库点数线性增长；同一路径共用这个集合的知识库一起受影响。
- **每 60 秒重扫时库会短暂显示 `syncing`**：这个瞬间提问可能拿到 409（无变化时同步很快，窗口很小）。
- **单路径单集合、一次只跑一个同步**：worker 是单任务队列，多个路径会排队；指向同一路径的多个知识库共用一个集合，不会重复索引。
- **模型要点名引用编号**：小模型偶尔会把来源编号标错（citations 本身是正确的命中列表）。建议用较强的聊天模型（如 qwen2.5:7b 以上）。
- **拉镜像超时**：Docker Hub 直连超时时可用国内镜像后缀，例如：

```bash
docker pull docker.m.daocloud.io/library/python:3.12-slim
docker tag  docker.m.daocloud.io/library/python:3.12-slim python:3.12-slim
docker compose up -d --build
```

---

## 十、常见问题

**`/api/health` 里 ollama=false，或问答报连不上 ollama**

kb 容器用 host 网络，直接访问宿主回环 `127.0.0.1:11434`。先确认宿主 ollama 在跑、`ss -lntp | grep 11434` 是 `127.0.0.1:11434`、已 `ollama pull nomic-embed-text`；再在容器里验一次：`docker compose exec -T kb python3 -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:11434/api/tags').status)"`。**不要**为排障把 `OLLAMA_HOST` 改成 `0.0.0.0`：ollama 没有鉴权，暴露出去有风险，host 网络下 `127.0.0.1` 就够。

**端口 8120 被占**

改 `docker-compose.yml` 里 `kb` 的 `command` 中的 `--port 8121`（host 网络，容器端口就是宿主端口，没有 `ports` 映射），再 `docker compose up -d`。页面里所有请求都用相对路径（`/api/...`），换端口不用改前端；只把访问地址换成新端口即可。

**`docker compose up` 报端口绑定失败 / 6333 冲突？**

本项目的 qdrant 只把 6333 映射到宿主回环 `127.0.0.1:6334`（不占宿主 6333），kb 用 host 网络直接监听 8120。若报 `Address already in use`：看是 8120（改 `command` 里的 `--port`）还是 6334（改 qdrant 的 `ports` 与 `QDRANT_URL`）。

**知识库一直 `failed`**

看 `GET /api/kbs/{id}` 的 `last_error`：常见是目录被删（「知识库目录不存在」）或 ollama 不可达（先拉 `nomic-embed-text`）。修好后点「重新扫描」。

**上传报 400 / 413 / 500**

看返回的 `detail`（都是中文）：

- 400「压缩包含非法条目 …」/「压缩包无法读取：不是有效的 zip」：zip slip 条目或损坏 / 非 zip 文件，整包未写入；
- 413：超过 `UPLOAD_MAX_BYTES` / `UNZIP_MAX_FILES` / `UNZIP_MAX_BYTES`（改 `.env` 后重建容器）；
- 400「知识库目录不存在」：该库的 `path` 在宿主 `docs/` 里被删了，先在宿主建回目录或删库重建；
- 500「写入文件 … 失败」：多半是宿主 `docs/` 权限不让容器里的进程写，检查目录属主与权限。

**改了 `.env` 没生效**

环境变量在容器创建时注入，改完要 `docker compose up -d`（必要时 `--force-recreate`）重建容器。

---

## 十一、目录结构与开发

```text
kb-system/
├── app/                 # FastAPI 应用
│   ├── config.py        # 环境变量配置（每次现读）
│   ├── db.py            # sqlite：kbs（条目）/ kb_paths（按路径的状态与集合名）/ kb_files（按路径 manifest）
│   ├── paths.py         # 按名字建目录、重名加后缀、列出 /kb 可用子目录
│   ├── pathguard.py     # /kb 路径守卫
│   ├── uploads.py       # 上传落盘与 .zip 预检解压（zip slip / 上限）
│   ├── parsers.py       # 采集 + 解析（md/txt/代码、pdf、docx）
│   ├── docbrowse.py     # 列目录、文档预览（md/txt/pdf/docx + 分块视图）、原文件类型、删除前的路径解析
│   ├── chunker.py       # 切块（行滑窗 + overlap）
│   ├── embed.py         # ollama /api/embed（带任务前缀，768 维）
│   ├── bm25.py          # 稀疏 BM25 词表与词频
│   ├── qdrant.py        # 集合管理、upsert/delete/查询、rebuild_collection
│   ├── manifest.py      # 增量比对（plan_sync）
│   ├── indexer.py       # 后台索引 worker（状态机 + 进度 + 定时重扫）
│   ├── search.py        # 混合检索（dense + sparse 融合）
│   ├── chat.py          # 聊天 provider（ollama / deepseek）+ 提示词 + SSE 解析
│   └── main.py          # 路由与 SSE
├── web/index.html       # 单页前端（无外部依赖）
├── tests/               # pytest，不依赖 docker / qdrant / ollama
├── docs/                # 知识库资料（容器内可写 /kb；samples 是内置示例库）
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

### 测试

用例只用 `tmp_path` 与 `TestClient`（HTTP 依赖用 MockTransport 替身），两种跑法结果一致。`tests/test_paths.py` 覆盖按名字建目录 / 重名后缀 / 共用路径 / 删除引用计数，`tests/test_upload.py` 覆盖上传、同名覆盖、zip 解压、zip slip 与三项上限，`tests/test_browse.py` 覆盖文件清单、文档预览（md / pdf / docx / 不支持 / 截断与中文截断）、原文件响应头与 `DELETE /file`（含路径守卫与删后重扫）：

```bash
cd kb-system
docker compose exec -T kb pytest -q     # 推荐：在应用容器里跑（python 3.12）
.venv/bin/pytest -q                     # 宿主 venv（需自己建：python3 -m venv .venv && .venv/bin/pip install -r requirements.txt）
```

注：宿主 `/usr/local/bin/python3` 没编译 `_sqlite3` 模块，用它建 venv 会 `ModuleNotFoundError: No module named '_sqlite3'`；换成带 sqlite3 的解释器（如 `/usr/bin/python3.10`）。

### 内置示例库

`docs/samples` 里放了 md、pdf、docx 各一份（正文含「蓝莓协议」的事实），配合 `http://localhost:8120` 一装上就能试问答。它只是个示例，不需要可以直接删除目录并在页面里删掉对应知识库。
