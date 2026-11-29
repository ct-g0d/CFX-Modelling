# CFX Modelling

这个仓库里目前有两样东西：一门**可以直接打开的双语离线 LLM 理论课**，以及它背后的数学建模研究线索。

![课程预览](ai-course/preview.png)

---

## 🎓 LLM 底座与前沿理论 · 双语离线课

**从条件概率与分词走到预训练、推理服务与前沿架构。不用装环境、不用联网、零外部依赖——双击一个文件就能开始。**

27 个模块（24 讲：`00` 导读、`P` 预备课、`01`–`22` 正文；3 个附录：`A` 术语表、`E` 自测、`F` 速查手册）· 中英双语 27/27 完整对照 · **3,740 处公式**（442 行间）· **155 道自测** · **362 条术语**（附录 A）· **228 张表格** · **55 个折叠深入块**。

数字由 `node ai-course/tools/stats.mjs` 与 `node ai-course/tools/validate.mjs` 生成（2026-11-29），预计完整阅读约 **20 小时**（最小闭环 6–8 小时）。零基础友好：配有专门的 **P 预备课**，从概率与梯度手算讲起。

| | |
|---|---|
| **马上开始** | 打开 [`ai-course`](ai-course/)，双击 **`index.html`** |
| **完整介绍** | [课程 README](ai-course/README.md)（课程地图、快捷键、目录结构与验证命令） |
| **零基础入口** | 按 `⌘K` 打开目录，选 **P 预备课** |
| **想直接查** | **附录 F · 速查手册**（公式 / 数字 / 超参 / 排错）与 **附录 A · 双语术语表** |
| **中英切换** | 右上角点击 **EN / 中文** 即时切换，全课 27 讲完整双语 |
| **想改内容** | 先读 [`ai-course/STYLE-CONTRACT.md`](ai-course/STYLE-CONTRACT.md)，改完跑 `python tools/bundle_content.py`、`node tools/validate.mjs` 与 `node tools/smoke.mjs` |
| **想记进度** | `cd ai-course && python progress_server.py` —— 学习进度会自动写进本地 `progress.json` |

课程按「先通读一遍，之后当手册查」的极简桌面阅读器设计：打开即续读上次章节，支持 `⌘K` 快速跳转、`/` 全文搜索、`← →` 翻页、顶部 27 段章节刻度尺与明暗主题切换。原 Part V（个人算力与工程实战）及原附录 B/C/D/G/H 已归档保留在 [`ai-course/archive/`](ai-course/archive/)。

---

## 🎧 Mathematical Crossfade Modelling

仓库的另一个线索是一个音频方向的研究项目：把歌曲之间的淡入淡出（crossfade）从「一个音量滑块」重新表述为一个带边界条件的数学优化问题——研究过渡曲线的几何与能量守恒、心理声学上的可听差异，以及「在只有几百条样本时，机器学习到底有没有加价值」。配套的研究指南以 PDF 形式在本地维护。

---

## 仓库结构

```text
.
├── ai-course/                # 双语离线 LLM 课程（可直接打开，无需构建）
│   ├── index.html            # 双击这个开始
│   ├── content/              # 中文内容（27 个 .js 模块）
│   ├── content-en/           # 英文内容（27 个 .js 模块）
│   ├── assets/               # 打包 bundle、本地 KaTeX 与 Inter 字体
│   ├── archive/              # 已归档的原 Part V 与附录 B/C/D/G/H
│   ├── tools/                # bundle_content.py / validate.mjs / smoke.mjs / stats.mjs
│   ├── progress_server.py    # 可选：把学习进度写进本地 progress.json
│   ├── STYLE-CONTRACT.md     # 写作契约
│   ├── TRANSLATION_BRIEF.md  # 英文翻译规范
│   └── README.md             # 课程详细说明
└── folder_icon.ico
```

---

## 说明

- **当前版本**：课程 **v5.0**（2026-11-28）——完整更新日志见 [`ai-course/README.md`](ai-course/README.md)
- **依赖**：无，双击 `ai-course/index.html` 即可离线阅读
- **学习进度**：默认存在浏览器本地，也可通过 `progress_server.py` 写进 `progress.json` 或在底栏导出/导入 JSON；`progress.json` 默认已被 `.gitignore` 忽略
- **许可证**：**代码用 [MIT](LICENSE)，课程内容用 [CC BY 4.0](LICENSE-CONTENT)**
