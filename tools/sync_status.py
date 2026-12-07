#!/usr/bin/env python3
"""PAIOS-001 任务 3：训练进度与评估报告同步生成器。

把 VM 本地的真实训练记录精选同步到 docs/status/（供 GitHub 仓库与 Space 模型中心消费）：
  机器可读源：registry/versions.json、kaggle-cnext 的 val/loss 历史、ledger 账本文本
  人工核验源：docs/status/curated.json（终判口径的 empty 指标、主线结论、终判文档索引）
产出：
  docs/status/metrics.json        结构化状态快照（带 generated_at 与逐项 source）
  docs/status/verdicts/*.md       curated.json 登记的终判/核断文档副本

口径红线：只写有出处文件的真实数字；无来源不生成。事件驱动运行——每棒完成、
终判落盘并在 curated.json 登记后，由日复盘链调用本脚本刷新，再走 GitHub 网页端提交。
纯标准库，无网络访问。
"""
import json, os, shutil, sys, datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "docs", "status")

def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def downsample(series, every=25):
    pts = [p for p in series if p["step"] % every == 0 or p["step"] == series[-1]["step"]]
    return [{"step": p["step"], "loss": p.get("loss"), "lr": p.get("lr")} for p in pts]

def main():
    os.makedirs(os.path.join(OUT, "verdicts"), exist_ok=True)
    curated = load(os.path.join(OUT, "curated.json"))
    versions = load(os.path.join(ROOT, "registry", "versions.json"))
    val_hist = load(os.path.join(ROOT, "kaggle-cnext", "output-v3", "sprint1", "val_history.json"))
    loss_full = load(os.path.join(ROOT, "kaggle-cnext", "output-v3", "sprint1", "loss_history.json"))
    ledger_path = os.path.join(ROOT, "ledger", "三平台日历账本.md")
    ledger_text = open(ledger_path, encoding="utf-8").read()

    copied = []
    for vd in curated["verdict_docs"]:
        src = os.path.join(ROOT, vd["file"])
        dst = os.path.join(OUT, "verdicts", os.path.basename(vd["file"].replace("终判", "verdict-teos").replace("核断定案", "verdict")) )
        # 保持可读文件名：日期目录前缀 + 原名
        dst = os.path.join(OUT, "verdicts", vd["file"].split("/")[-2] + "-" + os.path.basename(vd["file"]))
        shutil.copyfile(src, dst)
        copied.append({"title": vd["title"], "conclusion": vd["conclusion"],
                       "repo_path": os.path.relpath(dst, ROOT), "source": vd["file"]})

    metrics = {
        "schema": "paios001-status/1",
        "generated_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds"),
        "mainline": curated["mainline"],
        "in_flight": curated["in_flight"],
        "deployed": {v["version"]: {"status": v["status"], "role": v.get("role"),
                                    "val_loss_fixed512_v21": v.get("val_loss_fixed512_v21"),
                                    "train_final_loss": v.get("train_final_loss"),
                                    "safetensors_sha256": v.get("safetensors_sha256"),
                                    "deployed_at": v.get("deployed_at"),
                                    "endpoint": v.get("endpoint")}
                     for v in versions["versions"]},
        "deployed_current": versions["current"],
        "deployed_previous": versions["previous"],
        "val_anchors_mainline": val_hist,
        "loss_lr_series": {
            "label": "主线全程 loss/LR（Kaggle 镜像，每 25 步采样；源 kaggle-cnext/output-v3/sprint1/loss_history.json，共 %d 点）" % len(loss_full),
            "points": downsample(loss_full),
        },
        "empty_metrics": {"diag_set": curated["diag_set"], "rows": curated["empty_metrics"]},
        "verdicts": copied,
        "platform_ledger_source": "ledger/三平台日历账本.md（Modal 周期与 Kaggle 登记以账本原文为准，本快照不复制金额数字防口径漂移）",
        "ledger_synced": "三平台日历账本.md" in ledger_text,
    }
    out_path = os.path.join(OUT, "metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print("wrote", out_path)
    print("verdicts copied:", len(copied))

if __name__ == "__main__":
    sys.exit(main())
