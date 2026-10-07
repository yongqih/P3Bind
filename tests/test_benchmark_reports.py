"""The public report commands require only their documented inputs."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / 'scripts/analysis' / (name+'.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def suite(tmp_path):
    mod = load_script('summarize_neural_benchmarks')
    run = tmp_path / 'run'
    run.mkdir()
    manifest = dict(settings=['pbm_heldout'], models=['interaction_map_mj', 'prott5'],
                    folds=[0, 1], expected_runs=4, training=dict(seed=42, epochs=200))
    (run/'manifest.json').write_text(json.dumps(manifest))
    (run/'complete.json').write_text(json.dumps(dict(completed=4, expected=4)))
    rows = [dict(setting='pbm_heldout', model=m, fold=f, seed=42,
                 **{key: 0.5+f/10 for key in mod.METRICS})
            for m in manifest['models'] for f in manifest['folds']]
    pd.DataFrame(rows).to_csv(run/'neural_metrics.csv', index=False)
    return mod, run


def test_summary_without_private_files(tmp_path):
    mod, run = suite(tmp_path)
    report = tmp_path/'report'
    mod.summarize(run, report)
    assert len(pd.read_csv(report/'fold_metrics.csv')) == 4
    paired = pd.read_csv(report/'paired_changes_vs_cnn_mj.csv')
    assert len(paired) == 2
    assert (paired.filter(like='delta_') == 0).all().all()
    with pytest.raises(FileExistsError):
        mod.summarize(run, report)


def test_summary_rejects_wrong_fold(tmp_path):
    mod, run = suite(tmp_path)
    frame = pd.read_csv(run/'neural_metrics.csv')
    frame.loc[0, 'fold'] = 99
    frame.to_csv(run/'neural_metrics.csv', index=False)
    with pytest.raises(ValueError, match='Invalid fold table'):
        mod.summarize(run, tmp_path/'report')
    assert not (tmp_path/'report').exists()


def test_inference_export_and_no_overwrite(tmp_path):
    mod = load_script('append_inference_report')
    run, report = tmp_path/'run', tmp_path/'report'
    report.mkdir()
    (report/'RESULTS.md').write_text('# Benchmark\n')
    raw = dict(n_candidates=4, checkpoint_setting='pbm_heldout', checkpoint_fold=0,
               new_repeats=2, cached_repeats=2, new_warmup=1, cached_warmup=1,
               gpu='test device', torch='test', cpu_threads=1, workload='test',
               predictor_batch=512, encoder_batch=512, precision='float32', tf32=False, models=[])
    for name in mod.LABELS:
        checkpoint = run/f'pbm_heldout_fold0_{name}'/'best.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'test checkpoint identity')
        raw['models'].append(dict(model=name, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            cached_input_definition='test inputs',
            new_peptides=dict(seconds=[0.1, 0.2], median_seconds=0.15),
            cached_inputs=dict(seconds=[0.01, 0.02], median_seconds=0.015)))
    timing = tmp_path/'timing.json'
    timing.write_text(json.dumps(raw))
    mod.integrate(run, report, timing)
    assert len(pd.read_csv(report/'inference_metrics.csv')) == 10
    assert len(pd.read_csv(report/'inference_repeats.csv')) == 20
    with pytest.raises(FileExistsError):
        mod.integrate(run, report, timing)
