#!/usr/bin/env python3
"""Plot local plane error or fusion residual distributions from a GaRLIO run."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path
import sys

import numpy as np


def read_rows(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def load_run(directory):
    metadata = {row['key']: row['value'] for row in read_rows(directory / 'metadata.csv')}
    suffix = '_mps' if metadata.get('error_unit') == 'm/s' else '_m'
    frames = read_rows(directory / 'e_frame_stats.csv')
    histograms = read_rows(directory / 'e_frame_histogram.csv')
    bins = read_rows(directory / 'e_run_histogram.csv')
    if not frames:
        raise ValueError('No evaluated frames were recorded in this session.')
    if len(frames) != len(histograms):
        raise ValueError('Frame statistics and histograms differ in length; stop the node normally before plotting.')
    if len(bins) < 2:
        raise ValueError('The run histogram must contain finite bins and an overflow bin.')
    if float(bins[-1]['upper' + suffix]) != float('inf'):
        raise ValueError('The last histogram bin must be unbounded overflow.')
    keys = ['bin_{}'.format(i) for i in range(len(bins) - 1)] + ['overflow']
    counts = []
    for frame, histogram in zip(frames, histograms):
        if (frame['frame_id'], frame['timestamp']) != (histogram['frame_id'], histogram['timestamp']):
            raise ValueError('Frame timestamp or ID mismatch between statistics and histogram.')
        row = [int(histogram[key]) for key in keys]
        if min(row) < 0 or sum(row) != int(frame['valid_points']):
            raise ValueError('Histogram counts do not match the number of valid errors.')
        counts.append(row)
    # The overflow lower edge is the last finite edge.
    edges = np.array([float(b['lower' + suffix]) for b in bins])
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError('Finite histogram edges must increase strictly.')
    origin = Decimal(frames[0]['timestamp'])
    times = np.array([float(Decimal(row['timestamp']) - origin) for row in frames])
    if np.any(np.diff(times) < 0):
        raise ValueError('Sensor timestamps decreased; use a separate node run for each bag.')
    return {
        'metadata': metadata, 'frames': frames, 'histogram': np.array(counts, dtype=np.int64),
        'edges': edges, 'time': times,
        'suffix': suffix,
        'valid': np.array([int(row['valid_points']) for row in frames], dtype=np.int64),
    }


def plot_run(data, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    output.mkdir(parents=True, exist_ok=True)
    frames, edges = data['frames'], data['edges']
    counts = data['histogram'].sum(axis=0)
    total = int(counts.sum())
    if not total:
        raise ValueError('All recorded errors were invalid; no finite distribution is available.')
    fractions = counts.astype(float) / total
    metadata = data['metadata']
    unit = metadata.get('error_unit', 'm')
    residual_label = metadata.get('residual_label')
    quantity = 'Absolute ' + residual_label if residual_label else 'Local plane RMS error'
    axis_label = '{} ({})'.format(quantity, unit)
    population = ' ({})'.format(metadata['population']) if 'population' in metadata else ''
    thresholds = [
        (name, float(metadata[key]), color)
        for name, key, color in (
            ('e_low', 'e_low_m', 'tab:green'),
            ('e_high', 'e_high_m', 'tab:red'),
            ('map threshold', 'map_threshold_m', 'tab:purple'),
        ) if key in metadata
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].bar(edges[:-1], fractions[:-1], width=np.diff(edges), align='edge')
    axes[0].set_ylabel('Fraction of all valid observations')
    axes[0].set_title('{}{}\nOverflow ≥ {:.4g} {}: {:.2%}'.format(
        quantity, population, edges[-1], unit, fractions[-1]))
    axes[1].step(edges, np.r_[0, np.cumsum(fractions[:-1])], where='post')
    axes[1].set_ylabel('Cumulative fraction')
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel(axis_label)
    for axis in axes:
        for label, value, color in thresholds:
            axis.axvline(value, color=color, linestyle='--', label='{} = {:g} {}'.format(label, value, unit))
        axis.grid(alpha=0.2)
    if thresholds:
        axes[0].legend()
    fig.tight_layout()
    fig.savefig(output / 'e_distribution.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for name in ('p50', 'p90', 'p95', 'p99'):
        axes[0].plot(data['time'], [float(row[name + data['suffix']]) for row in frames], label=name.upper())
    for label, value, color in thresholds:
        axes[0].axhline(value, color=color, linestyle='--', label=label)
    axes[0].set_ylabel(axis_label)
    if residual_label:
        axes[0].set_title(quantity + population)
    axes[0].legend(ncol=4)
    axes[0].grid(alpha=0.2)
    axes[1].plot(data['time'], [float(row['invalid_fraction']) for row in frames], color='tab:red')
    axes[1].set_ylabel('Invalid fraction of input points')
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel('Sensor time since first evaluated frame (s)')
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / 'e_quantiles_over_time.png', dpi=160)
    plt.close(fig)

    valid = data['valid']
    probabilities = np.divide(data['histogram'].astype(float), valid[:, None],
                              out=np.zeros_like(data['histogram'], dtype=float), where=valid[:, None] > 0)
    # Keep large runs readable with bounded plot columns, preserving every frame.
    groups = np.array_split(np.arange(len(frames)), min(2000, len(frames)))
    heatmap = np.array([probabilities[group].mean(axis=0) for group in groups]).T
    centers = np.array([data['time'][group].mean() for group in groups])
    if len(centers) > 1:
        time_edges = np.r_[centers[0] - (centers[1] - centers[0]) / 2,
                           (centers[1:] + centers[:-1]) / 2,
                           centers[-1] + (centers[-1] - centers[-2]) / 2]
    else:
        time_edges = np.array([centers[0] - 0.5, centers[0] + 0.5])
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True,
                             gridspec_kw={'height_ratios': [4, 1]})
    mesh = axes[0].pcolormesh(time_edges, edges, heatmap[:-1],
                               norm=PowerNorm(gamma=0.5, vmin=0, vmax=max(1e-12, heatmap[:-1].max())))
    fig.colorbar(mesh, ax=axes.tolist(), label='Mean per-frame fraction per bin')
    for label, value, color in thresholds:
        axes[0].axhline(value, color=color, linestyle='--', label=label)
    axes[0].set_ylabel(axis_label)
    if thresholds:
        axes[0].legend()
    axes[0].set_title('Per-frame distributions' + population)
    axes[1].plot(data['time'], probabilities[:, -1], label='Overflow ≥ {:g} {}'.format(edges[-1], unit))
    axes[1].set_ylabel('Overflow fraction')
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].set_xlabel('Sensor time since first evaluated frame (s)')
    fig.savefig(output / 'e_distribution_heatmap.png', dpi=160)
    plt.close(fig)
    return total, int(counts[-1])


def plot_attribution(path, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    rows = read_rows(path)
    if not rows:
        return
    start = Decimal(rows[0]['timestamp'])
    times = [float(Decimal(row['timestamp']) - start) for row in rows]
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
    for axis, metric, title in zip(axes, ('position', 'attitude'), ('XYZ position', 'Attitude')):
        for sensor, color in (('LiDAR', '#17679c'), ('Radar', '#c75215')):
            key = '{}_{}_ratio'.format(sensor.lower(), metric)
            values = [float(row[key]) for row in rows]
            axis.plot(times, values, color=color, linewidth=1, marker='.', markersize=2, label=sensor)
        axis.set_title(title + ' — relative influence on the first IESKF update')
        axis.set_ylim(-0.02, 1.02)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.2)
        axis.legend(ncol=2, loc='upper right')
    axes[-1].set_xlabel('Sensor time since first evaluated frame (s)')
    fig.savefig(output / 'update_attribution.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path, help='Run directory or a single residual population directory')
    parser.add_argument('--output-dir', type=Path, help='Default: RUN_DIRECTORY/plots')
    args = parser.parse_args()
    try:
        root = args.run_directory
        output = args.output_dir or args.run_directory / 'plots'
        if (root / 'update_attribution.csv').is_file():
            plot_attribution(root / 'update_attribution.csv', output)
        if (root / 'metadata.csv').is_file():
            directories = [root]
        else:
            directories = sorted(
                path.parent for path in root.glob('*/*/metadata.csv')
                if path.parent.name in ('candidates', 'used'))
            if (root / 'local_plane' / 'metadata.csv').is_file():
                directories.insert(0, root / 'local_plane')
        if not directories:
            raise ValueError('No statistics directories found.')
        for directory in directories:
            data = load_run(directory)
            relative = directory.relative_to(root)
            if directory != root and not np.any(data['valid']):
                print('{}: no valid observations, skipping plots.'.format(relative))
                continue
            total, overflow = plot_run(data, output / relative)
            print('{}: {} evaluated frames, {} valid observations, {} overflow observations.'.format(
                relative, len(data['frames']), total, overflow))
        print('Plots: {}'.format(output.resolve()))
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, ImportError, csv.Error) as error:
        print('Cannot plot statistics: {}'.format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
