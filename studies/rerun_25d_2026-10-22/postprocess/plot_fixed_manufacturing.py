"""Standalone figures from completed fixed-manufacturing diagnostic CSVs; no solves.

PNG only. The title names the batch code from analysis_metadata.json; the sunset line follows the saved support sunset
of the runs.

Usage: python plot_fixed_manufacturing.py [--out ANALYSIS/fixed_manufacturing]
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_common  # noqa: E402

diag_common.single_thread_env()

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from layout import ANALYSIS  # noqa: E402

COLORS = {1.0: '#2563A6', 2.0: '#C16B25'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=ANALYSIS / 'fixed_manufacturing')
    base = diag_common.check_out_dir(ap.parse_args().out)
    summary = pd.read_csv(base / 'manufacturing_summary.csv')
    annual = pd.read_csv(base / 'manufacturing_annual.csv')
    meta = json.loads((base / 'analysis_metadata.json').read_text())
    batch = next(iter(meta['code_identity']['batches'].values()))
    code = f"snapshot {Path(batch['code_snapshot']).name}" if batch['code_snapshot'] else f"git {str(batch['git_commit'])[:7]}"
    groups = [('B1', 'threshold_plus20'), ('B1', 'delta150'), ('B2', 'threshold_plus20'), ('B2', 'delta150')]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), constrained_layout=True)
    for column, (b, band) in enumerate(groups):
        subset = summary[(summary.base == b) & (summary.price_band == band)]
        for cap in (1.0, 2.0):
            s = subset[subset.national_cap_multiplier == cap].sort_values('growth')
            x = s.growth.to_numpy()*100
            lower = s.objective_usd.to_numpy()/1e9
            upper = s.bound_usd.to_numpy()/1e9
            style = dict(color=COLORS[cap], marker='o' if cap == 1 else 's', linestyle='-' if cap == 1 else '--',
                         label=f'National cap ×{cap:.0f}', markersize=4, linewidth=1.5)
            axes[0, column].errorbar(x, lower, yerr=np.vstack([np.zeros(len(s)), np.maximum(0, upper-lower)]), capsize=4, **style)
            axes[1, column].plot(x, s.total_ordered_gwe, **style)
        axes[0, column].set_title(f'{b}: Δ = {subset.delta_usd_per_mwh.iloc[0]:.2f} USD/MWh')
        for row in (0, 1):
            axes[row, column].set_xticks([20, 30, 40])
            axes[row, column].grid(axis='y', alpha=.22)
            axes[row, column].set_xlabel('Manufacturing growth (%/year)')
    first, last = int(annual.year.min()), int(annual.year.max())
    axes[0, 0].set_ylabel('NPV: incumbent → bound\n(billion 2024 USD, PV)')
    axes[1, 0].set_ylabel(f'Ordered capacity of incumbent\n(GW nameplate, {first}–{last})')
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(f'Fixed-price manufacturing sensitivities — {code}, P0 platform\nUpper error bars show solver bounds; capacity paths are incumbent descriptions', fontsize=12)
    fig.savefig(base / 'fixed_price_manufacturing.png', dpi=180)
    plt.close(fig)
    order = summary.run_id.tolist()
    matrix = annual.pivot(index='run_id', columns='year', values='manufacturing_utilization').reindex(order)
    labels = [f"{r.base} {'+20' if r.price_band == 'threshold_plus20' else 'Δ150'} | {r.growth:.0%}, cap×{r.national_cap_multiplier:.0f}" for r in summary.itertuples()]
    fig, ax = plt.subplots(figsize=(14, 9), constrained_layout=True)
    im = ax.imshow(matrix.to_numpy(), aspect='auto', interpolation='nearest', vmin=0, vmax=1, cmap='Blues')
    ax.set_yticks(np.arange(len(order)), labels)
    cols = list(matrix.columns)
    ax.set_xticks(np.arange(len(cols)), [str(int(y)) for y in cols], rotation=90)
    per_group = len(order) // len(groups)
    for y in range(per_group, len(order), per_group):
        ax.axhline(y - .5, color='black', linewidth=.8)
    sunsets = sorted(summary.support_sunset_year.dropna().astype(int).unique())
    sunset = sunsets[0] if len(sunsets) == 1 else None
    if sunset in cols:
        ax.axvline(cols.index(sunset)+.5, color='#C16B25', linewidth=1.6)
    note = f'; orange line follows the saved P0 support-eligibility sunset ({sunset})' if sunset in cols else ''
    ax.set_xlabel('Order year' + note)
    ax.set_title('Annual manufacturing utilization = ordered modules / usable whole-plant module cap\nWhite cells are zero orders; 100% utilization alone does not establish a positive marginal value', fontsize=12)
    color = fig.colorbar(im, ax=ax, fraction=.025, pad=.015)
    color.set_label('Utilization')
    fig.savefig(base / 'annual_manufacturing_utilization.png', dpi=180)
    plt.close(fig)
    print('Saved two PNG figures under', base)


if __name__ == '__main__':
    main()
