"""Plot validation learning curves on identical environment-step axes."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.group_e import CASES


def main():
    fig,axes=plt.subplots(1,3,figsize=(15,4.2),sharex=True,sharey=True)
    for ax,delay in zip(axes,[6,8,12]):
        for case in CASES:
            runs=[]
            for seed in [0,1,2]:
                path=Path('outputs/group_e')/f'{case}_d{delay}_s{seed}'/'eval.csv'
                rows=list(csv.DictReader(path.open()))
                steps=np.array([int(r['environment_steps']) for r in rows])
                assert np.array_equal(steps,np.arange(10000,600001,10000))
                runs.append([float(r['success_rate']) for r in rows])
            values=np.array(runs)
            line,=ax.plot(steps/1000,values.mean(0),label=case,linewidth=1.5)
            ax.fill_between(steps/1000,values.min(0),values.max(0),color=line.get_color(),alpha=.08)
        ax.set_title(f'd = {delay}')
        ax.set_xlabel('Training environment steps (thousands)')
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Validation task success rate')
    axes[0].set_ylim(0,1)
    axes[-1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1))
    fig.suptitle('Double DQN ablations: mean of 3 seeds; shading = seed range')
    fig.tight_layout()
    for suffix in ['png','pdf']:
        fig.savefig(Path('results/group_e')/f'validation_curves.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()
