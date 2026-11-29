# LLM 底座与前沿理论 · 双语离线课

离线可读、中英双语（中文 / English）的 LLM 理论课程。双击 [`index.html`](index.html) 即可开始，无需构建、无需联网、零外部 CDN 依赖（KaTeX 与 Inter 字体均已内置）。

## 课程规模（v5.0）

由 `node tools/stats.mjs` 与 `node tools/validate.mjs` 实测（2026-11-29）：

- **27 个模块**（24 讲：`00` 导读、`P` 预备课、`01`–`22` 正文；3 个附录：`A` 术语表、`E` 自测、`F` 速查手册），中英 27/27 完整对照
- **3,740 处公式**（含 442 行间公式）· **155 道自测** · **228 张表格** · **55 个折叠深入块** · **362 条术语**（附录 A）
- **预计阅读时长**：约 1,200 分钟 ≈ **20 小时**（最小闭环 6–8 小时，完整通读约 18–20 小时）

| 部分 | 模块 | 主题 |
| :--- | :--- | :--- |
| **0 · 导读与预备** | `00`, `P` | 路线图、零基础数学与直觉预备课 |
| **I · 底座原理** | `01`–`05` | 语言模型、分词与数据、注意力机制、Transformer 解剖、预训练 |
| **II · 训练与推理原理** | `06`–`09` | 并行训练、微调与对齐、推理与部署、评估与科研方法 |
| **III · 架构与系统工程** | `10`–`15` | 算力法则、数据工程、MoE、长上下文、压缩与合并、推理 Serving 引擎 |
| **IV · 前沿方向** | `16`–`22` | 蒸馏、测试时计算、检索增强、智能体系统、安全与对齐、前沿架构、机器意识 |
| **附录** | `A`, `E`, `F` | 双语术语表、20 题综合自测、公式与超参速查手册 |

## 使用方式

- **开始阅读**：直接打开 `index.html`（有阅读记录时自动续读上次章节，否则从 `00` 导读开始）。
- **快捷键**：`⌘K` / `Ctrl+K` 打开跳转面板 · `/` 全文搜索 · `← →` 上下翻页 · `Esc` 关闭面板或回到目录。
- **进度保存**：默认存在浏览器本地；可运行 `python progress_server.py` 自动落盘到 `progress.json`，或在底部状态栏手动导出 / 导入 / 重置进度。

---

## 更新记录

**v5.0**（2026-11-28）· 27 个模块 · 中英双语 · 桌面阅读器 · 纯理论精简
- 重构为极简桌面阅读器：去掉封面英雄区、独立索引页与常驻侧边栏，打开即续读
- 顶部应用栏（品牌 / 面包屑 / 全文搜索 / `⌘K` 跳转 / 中英切换 / 明暗切换）+ 27 段顶部章节刻度尺 + 底部状态栏（编号、本章进度、自测、时长、导出/导入/重置与落盘状态）
- 补齐 27/27 模块完整英文翻译（`content-en/` + `assets/course-bundle-en.js`），英文模式不显示中文副标题，术语表保留双语首列
- 字体切换为本地内置 Inter（`assets/fonts/inter/`），零外部请求；移除旧滚轮拦截，交回浏览器原生滚动
- 全课聚焦理论与可复算现实例子：归档 Part V（23–29）与附录 B/C/D/G/H 至 `archive/`，清零死链与实验块残留
- 清理 `README.md`、导读刻度尺文案、`index.html` 残留标签与 `validate.mjs` 旧实验警告

**v1.8**（2026-10-15）· 38 个模块 · 3,967 个公式（516 行间）· 175 道自测（含 5 道填空）· 365 条术语 · 37 个动手版块
- 章节切换强制回顶：切章与返回首页同步归零滚动位并在下一帧二次断言，配合 `history.scrollRestoration = 'manual'`，刷新/回退不再异步恢复旧滚动位
- 实时进度统一重绘：收敛到单一 `paintLiveProgress()`，切章先刷新总高度缓存再算进度
- 新增 SVG favicon 与 `theme-color` 元信息

**v1.7**（2026-10-07）· 38 个模块
- 暗黑模式首页全屏极光无缝沉浸；全局阅读进度游标重构为实时位置定位；读完标记与滚动进度解耦

**v1.6**（2026-10-07）· 38 个模块
- 极光视觉美学与深色模式升级；恢复经典浅色书卷配色；全局阅读深度实时追踪

**v1.5**（2026-10-07）· 38 个模块
- 后台空闲章节预热（`requestIdleCallback`）、切章动效、填空自测控件升级

· 许可：代码 [MIT](../LICENSE) / 内容 [CC BY 4.0](../LICENSE-CONTENT)

---

<details>
<summary><b>面向开发者：目录结构与验证方式</b>（点开）</summary>

### 目录结构

```text
ai-course/
├── index.html                  # 课程阅读器入口（离线单页壳）
├── content/                    # 中文内容源码（27 个 .js 模块）
├── content-en/                 # 英文翻译源码（27 个 .js 模块）
├── assets/
│   ├── course-bundle.js        # 打包后的中文全量 bundle
│   ├── course-bundle-en.js     # 打包后的英文全量 bundle
│   ├── katex/                  # 本地化 KaTeX 与数学字体
│   ├── fonts/inter/            # 本地化 Inter woff2 字体
│   └── favicon.svg
├── archive/
│   ├── part-v/                 # 已归档的原 Part V（23–29）
│   └── appendices/             # 已归档的原附录 B/C/D/G/H
├── tools/
│   ├── bundle_content.py       # 重新打包中/英文 bundle
│   ├── validate.mjs            # 静态内容自检（HTML、公式、自测、表格、死链）
│   ├── smoke.mjs               # 外壳与离线自检（bundle 新鲜度、KaTeX、零 CDN）
│   └── stats.mjs               # 输出最新统计数据
├── progress_server.py          # 可选：本地 HTTP 服务，将进度写入 progress.json
├── STYLE-CONTRACT.md           # 内容写作契约
├── TRANSLATION_BRIEF.md        # 英文翻译规范
└── EVAL-CONTRACT.md            # 评估代理只读契约
```

### 改内容后的标准验证

```bash
cd ai-course
python tools/bundle_content.py
node tools/validate.mjs
node tools/smoke.mjs
node tools/stats.mjs
```

</details>
