"""Add within-PDZ ranking diagnostics to saved predictions; never modify source runs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from p3bind.ranking import within_pdz_ranking, read_prediction_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, nargs='+', required=True,
                        help='CSV files containing PDZ, PBM6, censor flags, y_true, y_pred')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--min-gap', type=float, default=0.0)
    args = parser.parse_args()
    if not np.isfinite(args.min_gap) or args.min_gap < 0:
        parser.error('Minimum gap must be finite and nonnegative')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summaries, files, reference = [], [], None
    for index, path in enumerate(args.predictions):
        frame = read_prediction_csv(path)
        if frame.pair_id.duplicated().any():
            raise ValueError('Duplicated pair IDs in predictions')
        identity = frame.sort_values('pair_id')[
            ['pair_id', 'pdz_sequence', 'pbm6', 'is_censored_label', 'y_true']].reset_index(drop=True)
        if reference is None:
            reference = identity
        else:
            pd.testing.assert_frame_equal(reference, identity, check_exact=True)
        summary, table = within_pdz_ranking(frame, args.min_gap)
        summary.update(source=str(path.resolve()), run=path.parent.name)
        summaries.append(summary)
        table.to_csv(args.output_dir / f'{index:02d}_{path.parent.name}_by_pdz.csv', index=False)
        files.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(summaries).to_csv(args.output_dir / 'ranking_comparison.csv', index=False)
    (args.output_dir / 'evaluation_settings.json').write_text(json.dumps(dict(
        matched_rows=len(reference), files=files, min_gap=args.min_gap,
        scope='Within-PDZ ranking of saved affinity predictions',
        ranking_source_sha256=hashlib.sha256(
            Path(__file__).resolve().parents[2].joinpath('src/p3bind/ranking.py').read_bytes()).hexdigest()
    ), indent=2), encoding='utf-8')
    print(pd.DataFrame(summaries)[['run', 'ranking_macro_spearman', 'ranking_macro_kendall_tau_b',
                                  'ranking_macro_pairwise_concordance', 'ranking_n_pdz_correlation']].to_string(index=False))


if __name__ == '__main__':
    main()
