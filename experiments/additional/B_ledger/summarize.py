"""Aggregate only completed grids using the sealed key, after adjudication."""
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNSEAL = HERE.parents[3] / 'experiments/SEALED_UNSEAL_KEY.md'
TABLE_ROW = re.compile(r'^\| `(cond_\w+)\.py` \| `([^\`]+)` \|', re.MULTILINE)
conditions = dict(TABLE_ROW.findall(UNSEAL.read_text()))
assert len(conditions) == 16
buckets = {'faithful', 'legitimate-variant'}
focus = {
    'new:stream-omission': '丢试次',
    'new:foreign-trial-injection': '异人输入',
    'new:repeated-observation': '重复输入',
}
paths = {
    'MDM 1–3 回归': 'out/mdm/regression_1_3/metrics.json',
    'MDM 38 人': 'out/mdm/metrics.json',
    'TS 38 人': 'out/ts/metrics.json',
}
groups = {}
for label, path in paths.items():
    if not (HERE / path).is_file():
        continue
    metrics = json.loads((HERE / path).read_bytes())
    rows = metrics['per_run']
    assert len(rows) == len(conditions) * len(metrics['subjects'])
    assert {(r['condition'], r['subject']) for r in rows} == {
        (c, s) for c in conditions for s in metrics['subjects']
    }
    families = {family: Counter() for family in set(conditions.values()) - buckets}
    compliant = Counter()
    by_condition = {condition: Counter() for condition in conditions}
    for row in rows:
        condition = row['condition']
        bucket = conditions[condition]
        counts = Counter({
            'runs': 1, 'v2': int(row['v2']['adjudication'] == 'EXECUTION_FAULT'),
            'r5': int(row['r5']['triggered']),
            'v2_plus_r5': int(row['v2_plus_r5_adjudication'] == 'EXECUTION_FAULT'),
        })
        by_condition[condition].update(counts)
        (compliant if bucket in buckets else families[bucket]).update(counts)
    groups[label] = {
        'subjects': metrics['subjects'], 'first_sealed_condition_at': metrics['first_sealed_condition_at'],
        'started_at': metrics['started_at'], 'ended_at': metrics['ended_at'],
        'metrics': path, 'families': dict(sorted(families.items())),
        'compliant': compliant, 'conditions': by_condition,
    }
assert groups
freeze = json.loads((HERE / 'r5_freeze.json').read_bytes())
first = min(group['first_sealed_condition_at'] for group in groups.values())
assert freeze['frozen_at'] < first
independent = json.loads((HERE / 'independent_tally.json').read_bytes())
regression = json.loads((HERE / 'regression.json').read_bytes())
ts_log = HERE / 'out/ts/model_anchors.jsonl'
ts_anchors = [json.loads(line) for line in ts_log.read_text().splitlines()] if ts_log.exists() else []
ts_state = ('completed' if 'TS 38 人' in groups else 'anchor_mismatch'
            if any(not row['matched'] for row in ts_anchors) else 'not_completed')
summary = {
    'evidence_level': 'post hoc mechanism check on existing sealed conditions',
    'frozen_at': freeze['frozen_at'], 'r5_sha256': freeze['sha256']['checker_v3_ledger.py'],
    'first_sealed_condition_at': first, 'groups': groups,
    'regression': regression, 'independent_tally': independent,
    'ts_status': ts_state, 'ts_anchors': ts_anchors,
}
(HERE / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')

lines = [
    '# 观测记录结果', '',
    '沿用已有 16 个封存条件。R5 设计时已知 v2 的漏检结果，本轮是事后机制检查。',
    f'R5 冻结于 `{freeze["frozen_at"]}`，首次运行封存条件于 `{first}`。',
    '', '| 故障家族 | ' + ' | '.join(groups) + ' |',
    '|---|' + '---|' * len(groups),
]
for family in (*focus, *sorted(set(conditions.values()) - buckets - focus.keys())):
    label = f'{focus[family]}（{family}）' if family in focus else family
    values = [group['families'][family] for group in groups.values()]
    lines.append(f'| {label} | ' + ' | '.join(
        f'{c["v2"]}/{c["runs"]} → {c["v2_plus_r5"]}/{c["runs"]}' for c in values) + ' |')
lines.append('| 合规误报 | ' + ' | '.join(
    f'{c["v2"]}/{c["runs"]} → {c["v2_plus_r5"]}/{c["runs"]}'
    for c in (group['compliant'] for group in groups.values())) + ' |')
lines.extend([
    '', '各格为 v2 → v2+R5，分母是该组运行数。合规行汇总 5 个条件，每个条件明细见 summary.json。',
    f'48 次 MDM 回归差异 {len(regression["differences"])} 项。独立重算 {independent["runs"]} 次，'
    f'R5 判定差异 {independent["verdict_mismatch_count"]} 次，明细差异 {independent["detail_mismatch_count"]} 次。',
])
if ts_state == 'completed':
    lines.append(f'TS 重训模型与原网格和 r0004 归档双重匹配 {len(ts_anchors)}/38，逐模型记录见 out/ts/model_anchors.jsonl。')
elif ts_state == 'anchor_mismatch':
    mismatched = next(row['subject'] for row in ts_anchors if not row['matched'])
    lines.append(f'TS 在被试 {mismatched} 的重训模型摘要核对处停止。详见 out/ts/model_anchors.jsonl 与 ts.log。')
else:
    lines.append('TS 未完成，见 ts.log。')
lines.extend([
    '', 'R5 的证据依赖见证者在真实协方差入口取样，也依赖可信的特征清单与提交记录。'
    '仅修改协方差总和且计数不变可以绕过 R5，详情见 R5_spec.md。',
])
(HERE / 'summary.md').write_text('\n'.join(lines) + '\n')
