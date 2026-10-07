"""Add inference-time measurements to a completed benchmark report."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

LABELS = {"cnn_concat": "CNN-concat", "interaction_map": "Interaction map",
          "interaction_map_mj": "CNN+MJ", "esm2_35m": "ESM2-35M", "prott5": "ProtT5"}


def integrate(run, report, timing):
    run, report, timing = Path(run), Path(report), Path(timing)
    outputs = [report / n for n in ["inference_metrics.csv", "inference_repeats.csv", "inference_settings.json"]]
    if any(p.exists() for p in outputs):
        raise FileExistsError("Inference results already exist; use a new report directory")
    if not (report / "RESULTS.md").is_file():
        raise FileNotFoundError("Generate the benchmark report before adding inference measurements")
    raw = json.loads(timing.read_text())
    names = [r["model"] for r in raw["models"]]
    if len(names) != len(LABELS) or set(names) != set(LABELS):
        raise ValueError("Exactly one timing result per benchmark model is required")
    n = raw["n_candidates"]
    if not isinstance(n, int) or n < 1:
        raise ValueError("Invalid candidate count")
    rows, repetitions = [], []
    for r in raw["models"]:
        checkpoint = run / f"{raw['checkpoint_setting']}_fold{raw['checkpoint_fold']}_{r['model']}" / "best.pt"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != r["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint differs from the measured model: {r['model']}")
        for key, count_key in [("new_peptides", "new_repeats"), ("cached_inputs", "cached_repeats")]:
            t = r[key]["seconds"]
            if len(t) != raw[count_key] or len(t) < 2 or not all(math.isfinite(v) and v > 0 for v in t):
                raise ValueError("Invalid timing repetitions")
            if not math.isclose(statistics.median(t), r[key]["median_seconds"], rel_tol=0, abs_tol=1e-12):
                raise ValueError("Reported timing median differs from the repetitions")
            rows.append(dict(model=r["model"], scenario=key, n_candidates=n,
                             checkpoint_setting=raw['checkpoint_setting'], checkpoint_fold=raw['checkpoint_fold'],
                             median_ms=1000*statistics.median(t), min_ms=1000*min(t), max_ms=1000*max(t),
                             repeats=len(t), candidates_per_second=n/statistics.median(t)))
            repetitions.extend(dict(model=r["model"], scenario=key, repeat=i+1, seconds=v)
                               for i, v in enumerate(t))
    settings = {k: raw[k] for k in ['gpu', 'torch', 'cpu_threads', 'workload', 'n_candidates',
                'predictor_batch', 'encoder_batch', 'precision', 'tf32', 'checkpoint_setting',
                'checkpoint_fold', 'new_warmup', 'new_repeats', 'cached_warmup', 'cached_repeats']}
    settings['exclusions'] = ['model loading', 'one-time PDZ encoding', 'disk I/O']
    settings['cached_inputs'] = {r['model']: r['cached_input_definition'] for r in raw['models']}
    for target, values in zip(outputs[:2], [rows, repetitions]):
        with target.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)
    with outputs[2].open('x', encoding='utf-8') as f:
        json.dump(settings, f, indent=2, allow_nan=False)
    lines = ['', '## 预测耗时', '',
             f'固定一个 PDZ，{n} 个六肽，单个模型检查点；单位 ms，中位数（最小–最大）。', '',
             '| 模型 | 新肽端到端 | 缓存输入后 |', '| --- | ---: | ---: |']
    for name, label in LABELS.items():
        cells = []
        for key in ['new_peptides', 'cached_inputs']:
            r = next(r for r in rows if r['model'] == name and r['scenario'] == key)
            cells.append(f"{r['median_ms']:.2f} ({r['min_ms']:.2f}–{r['max_ms']:.2f})")
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    lines += ['', f"设备：{raw['gpu']}；PyTorch {raw['torch']}；{raw['precision']}；TF32={raw['tf32']}。",
              '新肽计时包含分词、PBM 编码、传输及回归；不含加载模型、固定 PDZ 的一次性编码和磁盘读写。',
              'PLM 缓存的是 pooled embedding，CNN 缓存的是整数 token。缓存后的 PLM 仅运行回归头。',
              '该单模型固定 PDZ 工作量不等同于五成员设计 ensemble 的完整搜索时间。']
    with (report / 'RESULTS.md').open('a', encoding='utf-8') as f:
        f.write('\n'.join(lines)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['run', 'report', 'timing']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    integrate(a.run, a.report, a.timing)
