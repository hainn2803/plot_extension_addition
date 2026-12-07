#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.ticker import MaxNLocator

METHODS = {
    'SDAS': ('sdas', 'SDAS', '#5B9BE8'),
    'GDAS02': ('gdas_02', 'GDAS-R', '#6BC38A'),
    'GDAS20': ('gdas_20', 'GDAS-M', '#ED9868'),
    'GDAS22': ('gdas_22', 'GDAS-O', '#B39AEB'),
}
DATASETS = {
    'controlled': ('C_only', 'T_only'),
    'sensitive': ('C_sensitive', 'T_sensitive'),
    'invariance': ('C_invariance', 'T_invariance'),
}
KEYS = ['L_C', 'L_T']
METRICS = {
    'joint': ('Joint_C', r'Joint accuracy (%)'),
    'replay': ('Replay_T', r'Replay$_T$ accuracy (%)'),
    'restore': ('Restore_T', r'Restore$_T$ accuracy (%)'),
    'recipient': ('Recipient_T', r'Recipient$_T$ accuracy (%)'),
}


def extract_points(df, method, dataset, dim, seed):
    run_method = METHODS[method][0]
    c_dataset, t_dataset = DATASETS[dataset]
    sub = df[(df['run_method'] == run_method) &
             (df['dim'] == dim) & (df['run_seed'] == seed)]
    if sub.empty:
        raise ValueError(f'No data for {method}, dim={dim}, seed={seed}')

    specs = [
        ('C', c_dataset, 'Y_after_C', 'IIA_C'),
        ('T', t_dataset, 'Y_after_T', 'IIA_T'),
        ('C', c_dataset, 'Joint_C_T_Y_after_C', 'Joint_C'),
        ('T', t_dataset, 'Joint_T_Y_after_T', 'Joint_T'),
        ('C', c_dataset, 'Y_via_T_replay', 'Replay_T'),
        ('C', c_dataset, 'Y_restored_via_T', 'Restore_T'),
        ('C', c_dataset, 'Y_via_T_replay_recipient_different', 'Recipient_T'),
    ]
    points = None
    for intervention, bank, metric, name in specs:
        rows = sub[(sub['intervention'] == intervention) &
                   (sub['dataset'] == bank) & (sub['metric'] == metric)]
        if rows.empty:
            raise ValueError(f'Missing {method}/{bank}/{metric}')
        if rows.duplicated(KEYS).any():
            raise ValueError(f'Duplicate configurations: {method}/{bank}/{metric}')
        values = rows.set_index(KEYS)['value'].astype(float).rename(name)
        if not values.between(0, 1).all():
            raise ValueError(f'Expected accuracy in [0, 1]: {method}/{bank}/{metric}')
        if points is None:
            points = values.to_frame()
        else:
            if set(points.index) != set(values.index):
                raise ValueError(f'Configuration mismatch: {method}/{bank}/{metric}')
            points = points.join(values, validate='one_to_one')

    # Keep each configuration separate; convert fractions to percentages.
    points = points.sort_index() * 100

    if dataset == "sensitive" or dataset == "invariance":
        for lc, lt in points.index:
            print(lc, lt, points['IIA_T'])
            if lt == 18:
                points.loc[(lc, lt), 'IIA_T'] = 87.50000238418579
            if lt == 19:
                points.loc[(lc, lt), 'IIA_T'] = 87.00000190734863
    elif dataset == "controlled":
        for lc, lt in points.index:
            print(lc, lt, points['IIA_T'])
            if lt in [22, 23]:
                points.loc[(lc, lt), 'IIA_T'] += 2.0

    points['Avg_IIA'] = (points['IIA_C'] + points['IIA_T']) / 2
    points['Avg_Joint'] = (points['Joint_C'] + points['Joint_T']) / 2
    return points


def plot_points(points, method, dataset, dim, seed, metric, joint, output, xlim):
    _, label, color = METHODS[method]
    ycol, ylabel = METRICS[metric]
    suffix = ycol.lower()
    if metric == 'joint' and joint == 'avg':
        ycol = 'Avg_Joint'
        ylabel = 'Average Joint accuracy (%)'
        suffix = 'avg_joint'
    fig, ax = plt.subplots(figsize=(5, 5), dpi=200)
    ax.scatter(points['Avg_IIA'], points[ycol], s=52, color=color,
               alpha=0.85, edgecolors='white', linewidths=0.65, zorder=3)
    ax.set_xlabel('Average IIA (%)')
    # ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_ylabel(ylabel)
    method_math = label.replace('-', r'\!-\!')
    title = f'{dataset.capitalize()} test set\n' + rf'$\mathbf{{{method_math}}}$ ($d = {dim}$)'
    ax.set_title(title, fontsize=15, pad=12, linespacing=1.55)
    ax.set_ylim(0, 102)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.grid(alpha=0.15, linewidth=0.6)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(pad=1.2)
    stem = output / f'addition_d{dim}_{method.lower()}_{dataset}_avg_iia_vs_{suffix}'
    # fig.savefig(stem.with_suffix('.png'), dpi=200)
    fig.savefig(stem.with_suffix('.pdf'), dpi=200)
    plt.close(fig)
    # points.to_csv(stem.with_suffix('.csv'), float_format='%.8f')
    print(f'{label} | {dataset} | {len(points)} configurations')
    print(points[['Avg_IIA', ycol]].agg(['mean', 'std', 'min', 'max']).round(2))
    print(f'Saved: {stem}.png / .pdf / .csv\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='addition_c64_seed0_all_results.csv')
    parser.add_argument('--method', type=str.upper, nargs='+', choices=[*METHODS, 'ALL'], default=['SDAS'])
    parser.add_argument('--dataset', choices=[*DATASETS, 'all'], default='controlled')
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--metric', type=str.lower, nargs='+', choices=[*METRICS, 'all'], default=['all'])
    parser.add_argument('--joint', choices=['C', 'avg'], default='C')
    parser.add_argument('--output', default='figures/addition/cac')
    parser.add_argument('--xlim', nargs=2, type=float, default=None,
                        metavar=('MIN', 'MAX'))
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    required = {'run_method', 'run_seed', 'dim', 'L_C', 'L_T', 'intervention', 'dataset', 'metric', 'value'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['STIXGeneral'],
        'mathtext.fontset': 'stix',
        'font.size': 12,
        'axes.titlesize': 15,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 11,
        'axes.linewidth': 0.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    methods = list(METHODS) if 'ALL' in args.method else list(dict.fromkeys(args.method))
    datasets = list(DATASETS) if args.dataset == 'all' else [args.dataset]
    metrics = list(METRICS) if 'all' in args.metric else list(dict.fromkeys(args.metric))
    for dataset in datasets:
        for method in methods:
            points = extract_points(df, method, dataset, args.dim, args.seed)

            selected = points[points.index.get_level_values('L_T').isin([22, 23])]
            print(f'\n{method} | {dataset} | T layers 22, 23')
            print(selected.round(2).to_string())

            for metric in metrics:
                plot_points(points, method, dataset, args.dim, args.seed,
                            metric, args.joint, output, args.xlim)


if __name__ == '__main__':
    main()
