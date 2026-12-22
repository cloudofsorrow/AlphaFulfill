"""Apply the g015 re-review tags directly into the run's latest checkpoint.

Authorized by the operator (2026-12-09): replace the three runtime-only g015
tags with the three new cost-focused tags, deactivate the superseded g011
Bellman tags, and commit the result as a new checkpoint via the wrapper's own
commit_checkpoint (which appends a properly hash-chained journal event).
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from astra_api import BASE  # noqa: F401  (adds project root to sys.path)

from experiment_store import RunLock, commit_checkpoint, read_json  # noqa: E402
from static.scripts.add_human_tag import upsert_human_tag  # noqa: E402
from static.src.utils.human_tags import HumanTagIndex, timestamp  # noqa: E402

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "astra-deepseek-001"
FEEDBACK = ROOT / "sessions" / "astra-deepseek-001" / "rounds" / "g00015" / "feedback.json"

REVIEWER = "DeepSeek V4 Pro via DSH/astra-deepseek-001"

OLD_G15 = {"cache-envelope-static-arrays", "bound-envelope-faces-and-sweeps",
           "remove-dead-bellman-and-fallback"}
OLD_G11 = {"enable-online-bellman-full-horizon", "densify-bellman-time-stock-grid"}

NEW_TAGS = {
    "sharper-dual-lower-temperature": {
        "targets": [244, 465, 366, 277],
        "scope": "presolve",
        "title": "降低对偶熵平滑温度，换取更锐利的机会成本价格",
        "instruction": (
            "在 presolve.py 的对偶拟合中，把熵平滑温度从当前约 0.008*w/unit 的基准降为 "
            "0.004*w/unit（减半），同时把 _ov_fit 的坐标上升 sweeps 上限翻倍并保留 "
            "largest_change<=convergence_tolerance 的提前 break，以补偿更锐利温度下的收敛难度；"
            "外层 presolve() 的迭代次数相应 +2。若某 item 在降温度后价格震荡不收敛，回退该 item 到原温度。"
            "保持其它一切不变（面分配、rewards 计算、量化）。"
        ),
        "rationale": (
            "g005 的 tighten-dual-convergence 标签（更多 sweeps/更严收敛）配合分层面预算把 cost 从 "
            "112353.79 压到 112291.69（-62），说明机会成本价格精度仍是有效杠杆；而 cost 自 g008 起停滞，"
            "当前温度下的价格可能已达该平滑度的精度上限。温度减半能让对偶更接近真实配置对偶，得到更锐利的"
            "稀缺性价格，直接作用于 dispatch 的每 item 机会成本。这是成本侧最直接、风险最低的改动。"
        ),
    },
    "saturate-envelope-horizon-mean": {
        "targets": [244, 465, 277],
        "scope": "presolve",
        "title": "用收敛曲线替换 envelope 的线性 h·mean 时间外推",
        "instruction": (
            "presolve 已有 scalar/joint 的在线 Bellman 递归代码。为每个 item 在其聚合 reward 分布上跑该递归"
            "并加“提前收敛停止”：当逐期增量 max(0, increments) 的最大值低于 1e-9（对有限 reward 分布必然在"
            "有限期收敛，因为当边际值达到最大 reward 后增量为 0）时停止，记录收敛期数 H_conv 与收敛曲线"
            "（在 times 网格上的 V_h 值）。把该曲线打包成每 item 的一个小表（8–16 个 (h, V_h) 样本，uint16，"
            "随 blob 存储），替代 dispatch 中 envelope 分支的 target=h*means：target 改为按 h 在打包曲线上"
            "插值（曲线按该 face 的 mean 归一，保持各 face 的相对差异与噪声 spread 不变）。保留 envelope 的"
            "联合斜率 prices 与有限差分逻辑完全不动。若 H_conv 打包后超预算，优先给 impact 最高的 item。"
        ),
        "rationale": (
            "最优个体 envelope 的 intercept 用 h*mean 线性外推，但真实延续需求盈余 A_h 随 h 凹增并在边际达到"
            "最大 reward 后完全饱和（有限收敛）；线性外推在早期/晚期任一方向都引入系统偏差，且该偏差通过 "
            "min_f 面选择影响有限差分的机会成本。Bellman 表早前差于 envelope 是因为它连联合斜率一起替换、丢了"
            "联合校准；本改法只替换时间维外推、保留联合斜率，取两者之长。递归提前收敛使其成本比全 10000 期"
            "递归低 10–100 倍，不再触发 300s 评估超时。"
        ),
    },
    "retain-dispatch-decode-cache": {
        "targets": [244, 465, 366, 277],
        "scope": "dispatch",
        "title": "保留并落实 dispatch 信封静态数组缓存",
        "instruction": (
            "沿用上一轮 cache-envelope-static-arrays 的指令：在 dispatch.py 的 _oj_opportunity（envelope 分支）"
            "按 item 缓存只依赖 artifact 的 prices/means/deviations 浮点数组解码（不存 S、不跨订单，遵守 R2），"
            "每到达只重算 h 相关项与有限差分。此条不改变任何机会成本数值，仅降 dispatch_time。"
        ),
        "rationale": (
            "同成本档位下 dispatch_time 仍有 1.55–2.19s 的差异空间，且评估总时间 = 60 次 dispatch + 20 次 "
            "presolve，dispatch 降速直接为上面两条 presolve 改动（更多 sweeps、收敛曲线）腾出 300s 评估预算，"
            "间接服务 cost。"
        ),
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deactivate(tag: dict, reason: str) -> None:
    tag["status"] = "deactivated"
    tag["deactivated_at"] = timestamp()
    tag["deactivated_by"] = REVIEWER
    tag["deactivation_reason"] = reason
    tag.setdefault("history", []).append(
        {"event": "deactivated", "at": timestamp(), "by": REVIEWER, "reason": reason}
    )


def main() -> None:
    ckpt = read_json(RUN / "checkpoints" / "00000055.json")
    print("loaded checkpoint 00000055, iteration =", ckpt.get("iteration"),
          "pop =", len(ckpt["population"]))

    for ind in ckpt["population"]:
        tags = ind.get("human_tags", [])
        for tag in tags:
            if tag.get("id") in OLD_G15 and tag.get("status") == "open":
                deactivate(tag, "superseded by g015 re-review (2026-12-09)")
            elif tag.get("id") in OLD_G11 and tag.get("status") == "open":
                deactivate(tag, "superseded by saturate-envelope-horizon-mean")
        for tag_id, spec in NEW_TAGS.items():
            if ind["id"] in spec["targets"]:
                ind["human_tags"] = upsert_human_tag(
                    ind.get("human_tags"),
                    tag_id=tag_id,
                    scope=spec["scope"],
                    title=spec["title"],
                    instruction=spec["instruction"],
                    rationale=spec["rationale"],
                    source=REVIEWER,
                )

    new_digest = sha256(FEEDBACK)
    print("new feedback digest:", new_digest)
    for r in ckpt.get("human_review_rounds", []):
        if r.get("review_id") == "astra-deepseek-001-g00015":
            r["decision"] = "tag"
            r["feedback_sha256"] = new_digest
            r["tag_updates"] = {str(i["id"]): i.get("human_tags", [])
                                for i in ckpt["population"]}

    with RunLock(RUN):
        committed = commit_checkpoint(RUN, ckpt)
    print("committed new checkpoint:", committed)

    HumanTagIndex.from_population(RUN, ckpt["population"]).save()
    print("human_tags index regenerated")

    # report resulting open tags
    for ind in sorted(ckpt["population"], key=lambda x: x["id"]):
        opens = [t["id"] for t in ind.get("human_tags", []) if t.get("status") == "open"]
        if opens:
            print(f"  id={ind['id']}: open={opens}")


if __name__ == "__main__":
    main()
