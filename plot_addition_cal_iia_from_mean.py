import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

INPUT = Path('addition_sdas_cal_iia_mean_summary.csv')
VARIABLES = ['C', 'T']
CMAP = LinearSegmentedColormap.from_list('paper_blue', ['#f5f8ff', '#1b64a2'])
CMAP.set_bad('#eeeeee')


def plot_heatmap(scores, layers, selected, output, dim, highlight=False):
    n_vars, n_layers = scores.shape
    fig, ax = plt.subplots(figsize=(16, 2.7))
    fig.subplots_adjust(left=0.055, right=0.98, top=0.93, bottom=0.4)
    ax.pcolormesh(np.ma.masked_invalid(scores), cmap=CMAP, vmin=0, vmax=1,
                  edgecolors='white', linewidth=0.5)
    ax.set_xlim(0, n_layers)
    ax.set_ylim(n_vars, 0)
    ax.set_xticks(np.arange(n_layers) + 0.5)
    ax.set_xticklabels(layers, fontsize=10)
    ax.set_yticks(np.arange(n_vars) + 0.5)
    ax.set_yticklabels(VARIABLES, fontsize=14, fontweight='bold', rotation=0)
    ax.set_xlabel('Layer', fontsize=12, labelpad=7)
    ax.tick_params(axis='both', length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(n_vars):
        for j in range(n_layers):
            value = scores[i, j]
            label = f'{100 * value:.1f}' if np.isfinite(value) else '–'
            color = 'white' if value >= 0.65 else '#222222'
            ax.text(j + 0.5, i + 0.5, label,
                    ha='center', va='center', fontsize=10, color=color)

    if highlight:
        for i, indices in enumerate(selected):
            if len(indices) == 0:
                continue
            groups = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)
            for group in groups:
                start, end = group[0], group[-1]
                ax.add_patch(Rectangle((start + 0.03, i + 0.03),
                                       end - start + 1 - 0.06, 0.94,
                                       fill=False, edgecolor='#C62828',
                                       linewidth=2.0, zorder=10))

    legend = fig.add_axes([0.28, 0.08, 0.44, 0.065])
    n_bins = 20
    for j, value in enumerate(np.linspace(0, 1, n_bins)):
        legend.add_patch(Rectangle((j, 0), 0.72, 1,
                                   facecolor=CMAP(value), edgecolor='none'))
    legend.set_xlim(0, n_bins - 0.28)
    legend.set_ylim(0, 1)
    legend.axis('off')
    legend.text(-0.6, 0.5, '0%', ha='right', va='center', fontsize=11, color='#666666')
    legend.text(n_bins + 0.2, 0.5, '100%', ha='left', va='center', fontsize=11, color='#666666')

    name = f'addition_sdas_d{dim}_mean_blue'
    if highlight:
        name += '_promising'
    for ext in ['pdf', 'png']:
        path = output / f'{name}.{ext}'
        fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.05, facecolor='white')
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--output', type=Path, default=Path('addition_promising_dims'))
    parser.add_argument('--dims', type=int, nargs='+', default=[32, 64, 128, 256])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})

    # Read the precomputed summary only; no averaging or layer selection here.
    df = pd.read_csv(args.input)
    if df.duplicated(['dim', 'variable', 'layer']).any():
        raise ValueError('Duplicate summary rows')
    layers = np.arange(26)

    for dim in args.dims:
        scores = []
        selected = []
        for variable in VARIABLES:
            data = df[(df['dim'] == dim) & (df['variable'] == variable)]
            data = data.sort_values('layer')
            if not np.array_equal(data['layer'].to_numpy(), layers):
                raise ValueError(f'd={dim}, {variable}: expected rows for layers 0–25')
            values = data['mean_cal_iia'].to_numpy(dtype=float)
            observed = np.isfinite(values)
            if not observed.any() or not ((values[observed] >= 0) & (values[observed] <= 1)).all():
                raise ValueError(f'd={dim}, {variable}: invalid mean IIA')
            flags = data['promising'].astype('string').str.strip().str.lower()
            if not flags[observed].isin(['true', 'false']).all():
                raise ValueError(f'd={dim}, {variable}: invalid promising flag')
            indices = np.flatnonzero(observed & flags.fillna('false').eq('true').to_numpy(dtype=bool))
            scores.append(values)
            selected.append(indices)
            print(f'd={dim}, {variable}: promising={layers[indices].tolist()}')
            if not observed.all():
                print('  WARNING: incomplete layer sweep; promising region is provisional')

        for highlight in [False, True]:
            plot_heatmap(np.stack(scores), layers, selected, args.output, dim, highlight)
        print(f'  Valid C<T configurations: {sum(c < t for c in selected[0] for t in selected[1])}')


if __name__ == '__main__':
    main()
