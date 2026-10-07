"""Measure warmed fixed-PDZ inference with and without reusable PBM features.

One checkpoint per model; excludes model loading, PDZ setup and disk I/O.
Reports all repeated durations. Never retrains or overwrites an output.
"""
import contextlib
import argparse
import csv
import gc
import io
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from p3bind.benchmark_run import build_model, check_hashes
from p3bind.model import AA_TO_INT, PAD_IDX
from p3bind.plm import FrozenProteinEncoder, canonical, sha256, validate_cache

REPO = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--model-cache', type=Path, default=REPO / '.cache/plm_models')
parser.add_argument('--encoder-batch', type=int, default=512)
args = parser.parse_args()
assert args.encoder_batch > 0
RUN = args.run.resolve()
manifest = json.loads((RUN / 'manifest.json').read_text())
OUTPUT = args.output.resolve()
assert not OUTPUT.exists(), 'Never overwrite timing results'
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
input_paths = [manifest['dataset'], *manifest['cache_paths'].values()]
input_hashes = {p: manifest['sha256'][p] for p in input_paths}
check_hashes(input_hashes)
with Path(manifest['dataset']).open(newline='') as stream:
    seq_rows = [(r['pdz_sequence'], r['pbm_sequence_10aa']) for r in csv.DictReader(stream)]
pdz = sorted({canonical(a) for a, _ in seq_rows if len(a) >= 94})[0]
pbms = sorted({canonical(b, pbm=True) for _, b in seq_rows})
del seq_rows
n = len(pbms)
device = torch.device('cuda')
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(42)


def tokenize():
    p = canonical(pdz)
    p = [AA_TO_INT[a] for a in p] + [PAD_IDX] * (94 - len(p))
    b = [[AA_TO_INT[a] for a in canonical(s, pbm=True)] for s in pbms]
    return torch.tensor([p] * n, dtype=torch.long), torch.tensor(b, dtype=torch.long)


@torch.inference_mode()
def score(model, p, b):
    result = []
    for i in range(0, n, 512):
        result.append(model(p[i:i+512].to(device), b[i:i+512].to(device)).cpu())
    return torch.cat(result)


def encode(encoder, seqs):
    # Discard progress messages in both warmup and measured paths.
    with contextlib.redirect_stdout(io.StringIO()):
        return encoder.encode(seqs, batch_size=args.encoder_batch)


def measure(fn, warmup, repeats):
    for _ in range(warmup):
        output = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        assert output.shape == (n,) and torch.isfinite(output).all()
    med = statistics.median(times)
    return dict(seconds=times, median_seconds=med,
                mean_seconds=statistics.mean(times), sd_seconds=statistics.stdev(times),
                min_seconds=min(times), max_seconds=max(times),
                candidates_per_second=n/med, amortized_ms_per_candidate=med*1000/n), output


result = dict(started_utc=datetime.now(timezone.utc).isoformat(), gpu=torch.cuda.get_device_name(),
              torch=str(torch.__version__), cpu_threads=torch.get_num_threads(),
              workload='one fixed 94-aa PDZ, every unique PBM6 from released dataset; sequence-only timing',
              n_candidates=n, pdz=pdz, pbm_sha256=__import__('hashlib').sha256('\n'.join(pbms).encode()).hexdigest(),
              predictor_batch=512, encoder_batch=args.encoder_batch, precision='float32', tf32=False,
              power_policy='unchanged', script_sha256=sha256(Path(__file__)), checkpoint_setting='pbm_heldout', checkpoint_fold=0, new_warmup=3, new_repeats=5, cached_warmup=20, cached_repeats=50, models=[])
print(json.dumps({k:v for k,v in result.items() if k not in ['pdz','models']}), flush=True)
for name in ['cnn_concat', 'interaction_map', 'interaction_map_mj', 'esm2_35m', 'prott5']:
    print('START ' + name, flush=True)
    torch.cuda.empty_cache()
    checkpoint = RUN / f'pbm_heldout_fold0_{name}/best.pt'
    checkpoint_hash = sha256(checkpoint)
    torch.cuda.synchronize()
    load_start = time.perf_counter()
    model = build_model(name).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device), strict=True)
    encoder = None
    if name in ['esm2_35m', 'prott5']:
        encoder = FrozenProteinEncoder(name, args.model_cache, device, local_files_only=True)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_start
    if encoder is None:
        p, b = tokenize()
        def fresh():
            fresh_p, fresh_b = tokenize()
            return score(model, fresh_p, fresh_b)
        pdz_setup_seconds = 0.0
        cached_label = 'pretokenized CPU inputs; no learned intermediate-feature reuse'
        feature_error = None
    else:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pdz_feature = encode(encoder, [pdz])
        torch.cuda.synchronize()
        pdz_setup_seconds = time.perf_counter() - t0
        p = pdz_feature.expand(n, -1).contiguous()
        b = encode(encoder, pbms)
        cache = validate_cache(torch.load(manifest['cache_paths'][name],
                                         weights_only=True, map_location='cpu'), name)
        assert encoder.file_hashes == cache['pretrained_file_sha256']
        index = {s:i for i,s in enumerate(cache['sequences'])}
        feature_error = max(float((cache['features'][index[pdz]]-pdz_feature[0]).abs().max()),
                            float((cache['features'][[index[s] for s in pbms]]-b).abs().max()))
        assert feature_error < 2e-5, feature_error
        del cache
        def fresh():
            new_features = encode(encoder, pbms)
            return score(model, p, new_features)
        cached_label = 'pooled features resident in CPU RAM; includes host-to-GPU transfer and scoring'
    fresh_stats, fresh_prediction = measure(fresh, warmup=3, repeats=5)
    cached_stats, cached_prediction = measure(lambda: score(model, p, b), warmup=20, repeats=50)
    prediction_error = float((fresh_prediction-cached_prediction).abs().max())
    assert prediction_error < 2e-5, prediction_error
    row = dict(model=name, checkpoint_sha256=checkpoint_hash, loading_seconds=load_seconds,
               first_pdz_setup_seconds=pdz_setup_seconds, cached_input_definition=cached_label,
               new_peptides=fresh_stats, cached_inputs=cached_stats,
               feature_reextraction_max_error=feature_error, fresh_cached_prediction_error=prediction_error)
    result['models'].append(row)
    print(json.dumps({k:v for k,v in row.items() if k not in ['new_peptides','cached_inputs']} |
                     {'new_peptides': {k:v for k,v in fresh_stats.items() if k != 'seconds'},
                      'cached_inputs': {k:v for k,v in cached_stats.items() if k != 'seconds'}}), flush=True)
    del model, encoder, p, b, fresh, fresh_prediction, cached_prediction
    gc.collect()
    torch.cuda.empty_cache()
    assert sha256(checkpoint) == checkpoint_hash
check_hashes(input_hashes)
result['inputs_unchanged'] = True
result['ended_utc'] = datetime.now(timezone.utc).isoformat()
with OUTPUT.open('x', encoding='utf-8') as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
print('DONE ' + str(OUTPUT), flush=True)
