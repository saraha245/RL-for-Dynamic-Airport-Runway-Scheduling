"""Supplementary publication close-ups; preserve original figures and statistics."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd

COLORS={'q_learning':'#2563eb','dqn':'#059669'}
NAMES={'q_learning':'Q-learning','dqn':'DQN'}
CORE=['low','medium','heavy']

def main(root):
    out=root/'publication_figures'; out.mkdir(parents=True,exist_ok=True)
    read=lambda n: pd.read_csv(root/'tables'/f'{n}.csv')
    demand=read('demand_sensitivity'); cross=read('cross_traffic_summary'); asym=read('asymmetric_demand_summary'); coverage=read('state_coverage_summary'); robust=read('robustness_rankings'); rr=read('robustness_run_means'); runs=read('generalization_run_means')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    def save(fig,name):
        for ext in ('png','pdf'):
            p=out/f'{name}.{ext}'; fig.savefig(p,dpi=300,bbox_inches='tight'); print('Saved:',p)
        plt.close(fig)
    def series(ax,d,metric,scale=1,x='offered_demand',training=('medium','heavy'),ci=True):
        for (a,t),g in d[(d.metric==metric)&d.training_traffic.isin(training)].groupby(['agent_type','training_traffic']):
            g=g.sort_values(x); ax.errorbar(g[x]*100,g['mean']*scale,yerr=g.ci95_half_width*scale if ci else None,color=COLORS[a],ls='--' if t=='heavy' else '-',marker='o',ms=4,capsize=3,label=f'{NAMES[a]} ({t})')
        ax.grid(alpha=.2)
    def demand_axis(ax):
        ax.axvline(100,color='.5',ls=':'); ax.set_xticks(range(20,161,20)); ax.set_xlabel('Expected demand (% capacity)')
    def note(fig): fig.supxlabel('Mean ± 95% t interval (n=3 runs); bounds may exceed feasible values.',fontsize=9)
    for metric,name,label,scale in [('optimality_gap','optimality','Reward gap',1),('invalid_action_rate','invalid_actions','Invalid actions (%)',100),('total_urgent_delay','urgency','Urgent delay (aircraft-min)',1)]:
        fig,axs=plt.subplots(1,2,figsize=(8,3.6),layout='constrained')
        zs=[cross[(cross.metric==metric)&(cross.agent_type==a)].pivot(index='training_traffic',columns='test_scenario',values='mean').reindex(index=CORE,columns=CORE).values*scale for a in COLORS]
        norm=PowerNorm(gamma=.3,vmin=0,vmax=max(z.max() for z in zs) or 1)
        for ax,a,z in zip(axs,COLORS,zs):
            im=ax.imshow(z,norm=norm,cmap='YlOrRd'); ax.set_title(NAMES[a]); ax.set_xticks(range(3),CORE); ax.set_yticks(range(3),CORE); ax.set_xlabel('Test traffic'); ax.set_ylabel('Training traffic')
            for i,j in np.ndindex(z.shape): ax.text(j,i,f'{z[i,j]:.3g}',ha='center',va='center',color='white' if norm(z[i,j])>.7 else 'black')
        fig.colorbar(im,ax=axs,shrink=.8,label=label); fig.suptitle('Shared power color scale (exponent 0.3); original units'); save(fig,f'cross_traffic_{name}_detail')
    for metric,name,label,scale in [('optimality_gap','demand_optimality_detail','Reward optimality gap',1),('invalid_action_rate','demand_invalid_detail','Invalid actions (%)',100),('unnecessary_idle_rate','demand_idle_detail','Unnecessary idle (%)',100)]:
        fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
        for ax,t in zip(axs,['medium','heavy']):
            series(ax,demand,metric,scale,training=(t,)); demand_axis(ax); ax.set_title(t.title()+' training'); ax.set_ylabel(label); ax.legend(fontsize=8)
        note(fig); save(fig,name)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,t in zip(axs,CORE):
        g=coverage[(coverage.training_traffic==t)&np.isclose(coverage.landing_probability,coverage.takeoff_probability)].sort_values('offered_demand'); ax.errorbar(g.offered_demand*100,g['mean']*100,yerr=g.ci95_half_width*100,marker='o',capsize=3,color=COLORS['q_learning']); demand_axis(ax); ax.set_title(t.title()+' training'); ax.set_ylabel('Unseen states (%)'); ax.grid(alpha=.2)
    note(fig); save(fig,'state_coverage_detail')
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,m in zip(axs,['mean_gap','worst_gap']):
        d=robust[robust.metric==m].sort_values('mean',ascending=False)
        for i,r in enumerate(d.itertuples()):
            g=rr[(rr.agent_type==r.agent_type)&(rr.training_traffic==r.training_traffic)]; ax.scatter(g[m],np.full(len(g),i)+np.linspace(-.12,.12,len(g)),facecolors='none',edgecolors=COLORS[r.agent_type]); ax.errorbar(r.mean,i,xerr=r.ci95_half_width,fmt='D',color=COLORS[r.agent_type],capsize=3,ms=4)
        ax.set_yticks(range(len(d)),[f'{NAMES[r.agent_type]} ({r.training_traffic})' for r in d.itertuples()]); ax.set_title('Average gap' if m=='mean_gap' else 'Run-specific worst gap'); ax.set_xlabel('Reward gap'); ax.axvline(0,color='.5',ls=':')
    fig.suptitle('Open circles: individual runs; diamonds: mean ± 95% t interval'); save(fig,'robustness_individual_runs')
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for i,t in enumerate(['medium','heavy']):
        for j,load in enumerate([.8,1.2]):
            ax=axs[i,j]; d=asym[np.isclose(asym.offered_demand,load)].copy(); d['arrival_share']=d.landing_probability/load; series(ax,d,'optimality_gap',x='arrival_share',training=(t,)); ax.set_title(f'{t.title()} training · {load*100:.0f}% demand'); ax.set_xlabel('Arrival share (%)'); ax.set_ylabel('Reward gap'); ax.legend(fontsize=8)
    note(fig); save(fig,'asymmetric_optimality_detail')
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,a in zip(axs,COLORS):
        d=runs[(runs.agent_type==a)&(runs.training_traffic=='medium')&np.isclose(runs.landing_probability,runs.takeoff_probability)]
        for run,g in d.groupby('run_id'):
            g=g.sort_values('offered_demand'); ax.plot(g.offered_demand*100,g.optimality_gap,marker='o',label=f'Run {run}')
        demand_axis(ax); ax.set_title(NAMES[a]+' (medium training)'); ax.set_ylabel('Reward gap'); ax.legend(); ax.grid(alpha=.2)
    save(fig,'medium_training_run_detail')
    print('Refined figures generated successfully.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('results/generalization')); main(p.parse_args().root)
