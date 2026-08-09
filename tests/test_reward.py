"""功能测试：GRPO 可验证奖励（RLVR）打分逻辑。

证明奖励完全由规则自动计算、可复现，无需人工标注。
"""
from __future__ import annotations

from cognition.reward import qc_json_reward, score_one


def test_perfect_output_full_reward():
    text = ('{"defect_type":"scratches","location":"中部",'
            '"severity":"high","cause":"轧制","suggestion":"复检"}')
    assert score_one(text) == 1.0


def test_no_json_zero_reward():
    assert score_one("没有任何结构化内容") == 0.0


def test_parsable_but_incomplete():
    # 能解析(+0.4) + 类别命中(+0.2)，但字段不全/severity缺 -> 不给中间0.4
    text = '{"defect_type":"patches"}'
    assert score_one(text) == 0.6


def test_invalid_severity_loses_middle_reward():
    text = ('{"defect_type":"scratches","location":"x",'
            '"severity":"critical","cause":"a","suggestion":"b"}')
    # 解析0.4 + 类别0.2，severity 非法不给中间0.4
    assert score_one(text) == 0.6


def test_batch_adapter():
    comps = ['{"defect_type":"x"}', "garbage"]
    out = qc_json_reward(comps)
    assert isinstance(out, list) and len(out) == 2
    assert all(0.0 <= s <= 1.0 for s in out)
