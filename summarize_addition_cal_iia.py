import argparse
from pathlib import Path

import pandas as pd

INPUT = Path('addition_sdas_cal_iia_all_dims_seeds0123_full.csv')
OUTPUT = Path('addition_sdas_cal_iia_mean_summary.csv')
DIMS = [32]
SEEDS = [0, 1, 2, 3]
VARIABLES = ['C', 'T']
LAYERS = list(range(26))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--alpha', type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error('--alpha must be in [0, 1]')

    df = pd.read_csv(args.input)
    df = df[df['dim'].isin(DIMS) & df['seed'].isin(SEEDS)].copy()
    keys = ['dim', 'seed', 'variable', 'layer']
    if df.duplicated(keys).any():
        raise ValueError('Duplicate dimension/seed/variable/layer records')
    if not df['cal_iia'].between(0, 1).all():
        raise ValueError('Calibration IIA must be in [0, 1]')
    if not df['variable'].isin(VARIABLES).all() or not df['layer'].isin(LAYERS).all():
        raise ValueError('Unexpected variable or layer')

    summary = df.groupby(['dim', 'variable', 'layer'], as_index=False).agg(
        mean_cal_iia=('cal_iia', 'mean'),
        sd_cal_iia=('cal_iia', 'std'),
        n_seeds=('seed', 'nunique'),
    )
    if not (summary['n_seeds'] == len(SEEDS)).all():
        raise ValueError('An observed layer is missing one or more requested seeds')

    index = pd.MultiIndex.from_product([DIMS, VARIABLES, LAYERS],
                                       names=['dim', 'variable', 'layer'])
    summary = summary.set_index(['dim', 'variable', 'layer']).reindex(index).reset_index()
    summary['n_seeds'] = summary['n_seeds'].fillna(0).astype(int)
    summary['promising'] = pd.Series(pd.NA, index=summary.index, dtype='boolean')
    summary['full_sweep'] = False
    summary['alpha'] = args.alpha

    for dim in DIMS:
        for variable in VARIABLES:
            mask = (summary['dim'] == dim) & (summary['variable'] == variable)
            observed = mask & summary['mean_cal_iia'].notna()
            if not observed.any():
                raise ValueError(f'No observations for dim={dim}, variable={variable}')
            best = summary.loc[observed, 'mean_cal_iia'].max()
            selected = summary.loc[observed, 'mean_cal_iia'] >= best - args.alpha
            summary.loc[observed, 'promising'] = selected.to_numpy()
            complete = int(observed.sum()) == len(LAYERS)
            summary.loc[mask, 'full_sweep'] = complete
            chosen = summary.loc[observed].loc[selected, 'layer'].tolist()
            print(f'd={dim}, {variable}: best={best:.4f}, promising={chosen}, full sweep={complete}')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f'Saved {args.output}: {summary.mean_cal_iia.notna().sum()}/{len(summary)} observed layers')


if __name__ == '__main__':
    main()
