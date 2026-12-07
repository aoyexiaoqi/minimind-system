# docs/status — 训练进度与评估报告同步区（PAIOS-001 任务 3）

本目录是 minimind-system 的「对外状态层」：把 VM 本地工作区里的真实训练记录，
精选同步为仓库内可读的结构化快照，供 Space 模型中心与三方评审直接消费。

## 内容

| 文件 | 说明 |
|---|---|
| `metrics.json` | 结构化状态快照（schema `paios001-status/1`）：主线与在飞棒次、线上版本注册表摘要、主线 val 锚点、Loss/LR 采样序列、诊断集 empty 指标、终判索引。逐项带 source 出处。 |
| `curated.json` | 人工核验片段源：只收录已在 discussions 终判/核断文档中定版的数字。新增棒次终判后，先在此登记再跑同步。 |
| `verdicts/` | curated.json 登记的终判/核断文档副本（原文在 discussions/，此处为同步副本）。 |

## 同步机制

- 生成器：`tools/sync_status.py`（纯标准库、无网络）。机器可读源＝`registry/versions.json`、
  `kaggle-cnext/output-v3/sprint1/` 的 val/loss 历史、`ledger/三平台日历账本.md`（仅校验存在性，
  金额口径以账本原文为准，快照不复制金额数字防漂移）；人工源＝本目录 `curated.json`。
- **触发口径：事件驱动**。每棒完成、终判落盘且在 curated.json 登记后，由每日训练复盘链
  （minimind-daily-training-review）在收尾步骤运行 `python3 tools/sync_status.py` 刷新本目录，
  然后连同本次变更走 **GitHub 网页端提交**（2026-12-07 定版：GitHub 写操作走网页端、连接器只读）。
- 红线：无出处文件的数字不写；平台「运行状态」为登记级（提交登记＋账本），快照字段均带时点，
  不得呈现为实时监控。

## 首批同步（2026-12-07）

- metrics.json 已由本地真实记录生成并回读验证（val 锚点 9 个、Loss/LR 采样 96 点、empty 指标 5 行、终判 3 份）。
- 终判副本 3 份已入 verdicts/。
- 待办：本目录及 tools/sync_status.py 的 GitHub 网页端提交由主代理在浏览器通道执行（本批实施时网页通道被 Quartz 部署任务占用，未抢占）。
