"""Figure 3: five-fold ranking, paired regression differences and inference time.

A-C show all five outer folds, means and sample SD. D shows median and range
across timing repetitions. There are no significance tests.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--report-dir', type=Path, default=ROOT/'benchmarks/csbj_20261006')
parser.add_argument('--output-dir', type=Path, default=ROOT/'results/figures/matched_benchmark')
args = parser.parse_args()
OUT, REPORT = args.output_dir, args.report_dir
OUT.mkdir(parents=True, exist_ok=True)
if any((OUT/('Figure3_matched_benchmark.'+ext)).exists() for ext in ['pdf','svg','png']):
    raise FileExistsError('Use a fresh figure output directory')
data = pd.read_csv(REPORT/'fold_metrics.csv')
timing = pd.read_csv(REPORT/'inference_metrics.csv')
assert len(data) == 75 and len(timing) == 10
names = ['cnn_concat', 'interaction_map', 'interaction_map_mj', 'esm2_35m', 'prott5']
labels = ['CNN-concat', 'Interaction map', 'CNN+MJ', 'ESM2-35M', 'ProtT5']
colors = ['#747C87', '#A78D73', '#176E70', '#537FB0', '#8D669E']
assert not data.duplicated(['model','setting','fold']).any()
assert not timing.duplicated(['model','scenario']).any()
mpl.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial'],
                     'font.size':7, 'axes.titlesize':8, 'axes.labelsize':7,
                     'xtick.labelsize':6.5, 'ytick.labelsize':6.5,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.linewidth':.6, 'pdf.fonttype':42, 'svg.fonttype':'none',
                     'legend.frameon':False})
fig, axs = plt.subplots(2, 2, figsize=(7.086614, 6.141732))
fig.subplots_adjust(left=.17, right=.98, bottom=.08, top=.92, wspace=.78, hspace=.56)
axA, axB, axC, axD = axs.ravel()
for ax, letter, title in zip(axs.ravel(), 'ABCD', [
        'New-peptide ranking', 'Paired ranking changes',
        'Regression across split settings', 'Prediction time for 424 peptides']):
    ax.set_title(title, loc='left', pad=13)
    ax.annotate(letter, xy=(0,1), xytext=(-19,15), textcoords='offset points',
                xycoords='axes fraction', fontweight='bold', fontsize=9,
                ha='right', va='bottom')
    ax.tick_params(width=.6, length=3)
pbm = data.loc[data.setting.eq('pbm_heldout')]
for i, (name, color) in enumerate(zip(names, colors)):
    v = pbm.loc[pbm.model.eq(name)].sort_values('fold').ranking_macro_spearman.to_numpy()
    assert len(v) == 5 and np.isfinite(v).all()
    axA.scatter(v, i+np.linspace(-.12,.12,5), s=11, c=color, alpha=.7, linewidths=0)
    axA.errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt='D', markersize=3.5,
                 color=color, capsize=2, linewidth=1.1)
axA.set_yticks(range(5), labels); axA.invert_yaxis(); axA.set_xlim(.1,.56)
axA.set_xlabel('Within-PDZ Spearman correlation')
base = pbm.loc[pbm.model.eq('interaction_map_mj')].sort_values('fold')
for i, name in enumerate([n for n in names if n != 'interaction_map_mj']):
    index = names.index(name)
    v = pbm.loc[pbm.model.eq(name)].sort_values('fold').ranking_macro_spearman.to_numpy() - base.ranking_macro_spearman.to_numpy()
    axB.scatter(v, i+np.linspace(-.12,.12,5), s=11, c=colors[index], linewidths=0, alpha=.7)
    axB.errorbar(v.mean(), i, xerr=v.std(ddof=1), fmt='D', markersize=3.5,
                 color=colors[index], capsize=2, linewidth=1.1)
axB.axvline(0, color='#BBBBBB', linewidth=.7, linestyle='--', zorder=0)
axB.set_yticks(range(4), [labels[i] for i in [0,1,3,4]])
axB.invert_yaxis(); axB.set_xlim(-.24,.20); axB.set_xlabel('Spearman change from CNN+MJ')
for x, setting in enumerate(['random','pbm_heldout','pdz_heldout']):
    frame=data.loc[data.setting.eq(setting)]
    base=frame.loc[frame.model.eq('interaction_map_mj')].sort_values('fold').rmse.to_numpy()
    for j, name in enumerate(['esm2_35m','prott5']):
        v=frame.loc[frame.model.eq(name)].sort_values('fold').rmse.to_numpy()-base
        offset=x+(-.12 if j==0 else .12)
        axC.scatter(offset+np.linspace(-.035,.035,5),v,s=11,c=colors[j+3],alpha=.7,linewidths=0)
        axC.errorbar(offset,v.mean(),yerr=v.std(ddof=1),fmt='D',markersize=3.5,color=colors[j+3],capsize=2,linewidth=1.1)
axC.axhline(0,color='#BBBBBB',linewidth=.7,linestyle='--',zorder=0)
axC.set_xticks(range(3), ['Random','PBM held out','PDZ held out'])
axC.set_xlim(-.45,2.45); axC.set_ylim(-.15,.1)
axC.set_ylabel('RMSE change from CNN+MJ (pKd)')
axC.legend([Line2D([0],[0],marker='o',color=c,linestyle='',markersize=3) for c in colors[3:]],
           labels[3:],loc='lower left',fontsize=6.5)
for i,name in enumerate(names):
    for scenario, shift, marker in [('new_peptides',-.12,'o'),('cached_inputs',.12,'s')]:
        r=timing.loc[timing.model.eq(name)&timing.scenario.eq(scenario)].iloc[0]
        assert 0 < r.min_ms <= r.median_ms <= r.max_ms
        axD.errorbar(r.median_ms,i+shift,
                     xerr=[[r.median_ms-r.min_ms],[r.max_ms-r.median_ms]],
                     fmt=marker,markersize=3.8,color=colors[i],
                     markerfacecolor=colors[i] if scenario=='new_peptides' else 'white',
                     capsize=2,linewidth=.9)
axD.set_yticks(range(5),labels); axD.invert_yaxis(); axD.set_xscale('log')
axD.set_xticks([1,10,100,1000], ['1','10','100','1,000'])
axD.set_xlim(.4,1600); axD.set_xlabel('Batch prediction time (ms, log scale)')
fig.text(.655,.462,'●  Uncached peptides     □  Reused inputs',fontsize=6.5,ha='left')
fig.canvas.draw()
fig.savefig(OUT/'Figure3_matched_benchmark.pdf')
fig.savefig(OUT/'Figure3_matched_benchmark.svg')
fig.savefig(OUT/'Figure3_matched_benchmark.png', dpi=600)
plt.close(fig)
