"""Day5：构造 DPO 偏好对（chosen / rejected）。

chosen   = 规范 JSON、判级准确、字段完整
rejected = 多种坏模式（啰嗦包裹/缺字段/单词截断/判级错/非JSON）

ms-swift DPO 多模态格式（jsonl）：
  {"messages":[{"role":"user","content":"<image>..."},
               {"role":"assistant","content":"...好答案(chosen)..."}],
   "images":[...],
   "rejected_response":"...差答案..."}

⚠️ 经验教训（详见 docs/DEVLOG.md Day5）：
首版负例只有"啰嗦+缺字段"单一模式，DPO 在 beta=0.1/2epoch 下过优化（reward
margin 飙到 28+），模型把"简短"当成捷径，部分图退化成只吐一个词（如"斑块"），
合规率从 SFT 的 10/10 跌到 4/10。修复要点：
  1) 负例多样化（多种坏模式轮换），避免模型钻单一对比的空子；
  2) 显式加入"单词截断"负例，直接对抗观察到的退化模式；
  3) 配合训练侧调高 beta、减 epoch（见 train_dpo.sh）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from domains.registry import get_domain

# 6 种坏模式：轮换使用，让模型学到"完整合规 JSON 优于各类坏形式"，而非单一对比。
_FIELDS = ("defect_type", "location", "severity", "cause", "suggestion")


def _verbose_wrap(obj: dict, image_noun: str) -> str:
    """坏模式1：啰嗦自然语言包裹（违反"只输出JSON"）。"""
    return (f"经过我的仔细分析，这张{image_noun}的情况是这样的呢："
            + json.dumps(obj, ensure_ascii=False) + " 希望对你有帮助！")


def _drop_fields(obj: dict) -> str:
    """坏模式2：缺字段（只保留前两个）。"""
    bad = {k: obj[k] for k in list(obj)[:2]}
    return json.dumps(bad, ensure_ascii=False)


def _single_word(obj: dict) -> str:
    """坏模式3：单词截断——直接对抗观察到的退化模式（只吐 defect_type）。"""
    return obj.get("defect_type", "缺陷")


def _plain_text(obj: dict) -> str:
    """坏模式4：纯自然语言、完全无 JSON 结构。"""
    return (f"这张图看起来是{obj.get('defect_type','某种缺陷')}，"
            f"位置在{obj.get('location','表面')}，建议复查一下。")


def _wrong_severity(obj: dict) -> str:
    """坏模式5：判级字段非法（severity 取规定外的值）。"""
    bad = dict(obj)
    bad["severity"] = "非常严重"  # 不在 low/medium/high 内
    return json.dumps(bad, ensure_ascii=False)


def _broken_json(obj: dict) -> str:
    """坏模式6：JSON 语法损坏（缺右括号/引号）。"""
    s = json.dumps(obj, ensure_ascii=False)
    return s[: int(len(s) * 0.7)]  # 截断，破坏结构


_REJECTOR_NAMES = ("verbose", "drop_fields", "single_word",
                   "plain_text", "wrong_severity", "broken_json")


def make_rejected(chosen_obj: dict, idx: int, image_noun: str) -> str:
    """按 idx 轮换坏模式，保证负例多样、各模式均衡。"""
    mode = idx % 6
    if mode == 0:
        return _verbose_wrap(chosen_obj, image_noun)
    if mode == 1:
        return _drop_fields(chosen_obj)
    if mode == 2:
        return _single_word(chosen_obj)
    if mode == 3:
        return _plain_text(chosen_obj)
    if mode == 4:
        return _wrong_severity(chosen_obj)
    return _broken_json(chosen_obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="steel", choices=["steel", "road"])
    ap.add_argument("--sft", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    cfg = get_domain(args.domain)
    src = Path(args.sft or f"cognition/data/sft_{args.domain}.jsonl")
    if not src.exists():
        raise SystemExit(f"先生成 SFT 数据：{src} 不存在")

    out = Path(args.out or f"cognition/data/dpo_{args.domain}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    mode_count = {n: 0 for n in _REJECTOR_NAMES}
    with src.open(encoding="utf-8") as fin, out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if n >= args.limit:
                break
            rec = json.loads(line)
            user_msg = rec["messages"][0]
            chosen = rec["messages"][1]["content"]
            chosen_obj = json.loads(chosen)
            pair = {
                "messages": [user_msg, {"role": "assistant", "content": chosen}],
                "images": rec["images"],
                "rejected_response": make_rejected(chosen_obj, n, cfg.image_noun),
            }
            fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
            mode_count[_REJECTOR_NAMES[n % len(_REJECTOR_NAMES)]] += 1
            n += 1

    print(f"[{args.domain}] 已生成 {n} 条 DPO 偏好对 -> {out}")
    print("负例模式分布：")
    for name, c in mode_count.items():
        print(f"  {name:16s}: {c}")


if __name__ == "__main__":
    main()
