"""Publication figures from supplementary run-level statistical tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS={'fcfs':'#64748b','landing_priority':'#d97706','q_learning':'#2563eb','dqn':'#059669'}
NAMES={'fcfs':'FCFS','landing_priority':'Landing Priority','q_learning':'Q-learning','dqn':'DQN'}
CORE=['low','medium','heavy']

def main(root):
    tables=root/'tables'; out=root/'figures'; out.mkdir(parents=True,exist_ok=True)
    read=lambda name: pd.read_csv(tables/f'{name}.csv')
    cross=read('cross_traffic_summary'); demand=read('demand_sensitivity'); asym=read('asymmetric_demand_summary'); robust=read('robustness_rankings'); runs=read('generalization_run_means'); coverage=read('state_coverage_summary')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titleweight':'bold'})
    def save(fig,name):
        for ext in ['png','pdf']:
            path=out/f'{name}.{ext}'; fig.savefig(path,dpi=300,bbox_inches='tight'); print(f'Saved: {path}')
        plt.close(fig)
    def label(a,t): return NAMES[a]+(f' ({t})' if t!='baseline' else '')
    def matrix(metric,name,title,scale=1):
        fig,axs=plt.subplots(1,2,figsize=(8,3.6),layout='constrained')
        data=[cross[(cross.metric==metric)&(cross.agent_type==a)].pivot(index='training_traffic',columns='test_scenario',values='mean').reindex(index=CORE,columns=CORE).values*scale for a in ['q_learning','dqn']]
        vmax=max(np.max(x) for x in data) or 1
        for ax,a,z in zip(axs,['q_learning','dqn'],data):
            im=ax.imshow(z,vmin=0,vmax=vmax,cmap='YlOrRd'); ax.set_title(NAMES[a]); ax.set_xticks(range(3),CORE); ax.set_yticks(range(3),CORE); ax.set_xlabel('Test traffic'); ax.set_ylabel('Training traffic')
            for i in range(3):
                for j in range(3): ax.text(j,i,f'{z[i,j]:.2f}',ha='center',va='center',color='white' if z[i,j]>.65*vmax else 'black')
        fig.colorbar(im,ax=axs,shrink=.8,label=title); save(fig,name)
    matrix('optimality_gap','cross_traffic_optimality','Reward optimality gap')
    matrix('total_urgent_delay','cross_traffic_urgency','Urgent delay (aircraft-min)')
    matrix('invalid_action_rate','cross_traffic_invalid_actions','Invalid actions (%)',100)
    def curves(metrics,name,baselines=True,closeup=False):
        fig,axs=plt.subplots(1,len(metrics),figsize=(5*len(metrics),4.5),squeeze=False,layout='constrained'); axs=axs.ravel()
        for ax,(metric,title,scale) in zip(axs,metrics):
            d=demand[(demand.metric==metric)&(demand.training_traffic!='low')]
            for (a,t),g in d.groupby(['agent_type','training_traffic']):
                if (not baselines and t=='baseline') or (closeup and t!='medium'): continue
                g=g.sort_values('offered_demand'); x=g.offered_demand*100; y=g['mean']*scale; e=g.ci95_half_width*scale
                ax.errorbar(x,y,yerr=e,marker='o',markersize=3,capsize=2,linewidth=1.4,color=COLORS[a],linestyle='--' if t=='heavy' else '-',label=label(a,t))
            ax.axvline(100,color='0.5',linestyle=':',linewidth=1); ax.set_xticks(range(20,161,20)); ax.set_xlabel('Expected demand (% capacity)'); ax.set_ylabel(title); ax.grid(alpha=.2)
        axs[0].legend(fontsize=8,loc='best'); fig.suptitle('Mean and 95% t intervals across three runs',fontsize=10); save(fig,name)
    curves([('optimality_gap','Reward optimality gap',1)],'demand_optimality_gap',False)
    curves([('optimal_episode','Optimal episodes (%)',100)],'demand_optimal_episode_rate',False)
    curves([('throughput','Operations per step',1),('completion_rate','Completion (%)',100),('total_queue_delay','Queue delay (aircraft-min)',1)],'demand_efficiency')
    curves([('invalid_action_rate','Invalid actions (%)',100),('unnecessary_idle_rate','Unnecessary idle (%)',100)],'demand_policy_errors',False)
    curves([('absolute_completion_rate_gap','Absolute completion gap (pp)',100)],'demand_service_equity')
    def composition(metrics,name):
        fig,axs=plt.subplots(len(metrics),2,figsize=(10,3.7*len(metrics)),squeeze=False,layout='constrained')
        for i,(metric,title,scale) in enumerate(metrics):
            for j,load in enumerate([.8,1.2]):
                ax=axs[i,j]; d=asym[(asym.metric==metric)&np.isclose(asym.offered_demand,load)&(asym.training_traffic!='low')]
                for (a,t),g in d.groupby(['agent_type','training_traffic']):
                    g=g.sort_values('landing_probability'); ax.errorbar(g.landing_probability/load*100,g['mean']*scale,yerr=g.ci95_half_width*scale,color=COLORS[a],linestyle='--' if t=='heavy' else '-',marker='o',capsize=2,label=label(a,t))
                ax.set_title(f'{load*100:.0f}% expected capacity'); ax.set_xlabel('Arrival share of expected demand (%)'); ax.set_ylabel(title); ax.grid(alpha=.2)
        axs[0,0].legend(fontsize=7); save(fig,name)
    composition([('optimality_gap','Reward optimality gap',1)],'asymmetric_optimality')
    composition([('landing_completion_rate','Arrival completion (%)',100),('takeoff_completion_rate','Departure completion (%)',100)],'asymmetric_service_equity')
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax,metric,title in zip(axs,['mean_gap','worst_gap'],['Mean across 12 conditions','Mean of run-specific worst gaps']):
        d=robust[robust.metric==metric].sort_values('mean',ascending=False)
        for i,r in enumerate(d.itertuples()): ax.errorbar(r.mean,i,xerr=r.ci95_half_width,fmt='o',color=COLORS[r.agent_type],capsize=3)
        ax.set_yticks(range(len(d)),[label(r.agent_type,r.training_traffic) for r in d.itertuples()]); ax.set_title(title); ax.set_xlabel('Reward optimality gap'); ax.axvline(0,color='0.6',lw=1); ax.grid(axis='x',alpha=.2)
    save(fig,'robustness_comparison')
    fig,axs=plt.subplots(2,3,figsize=(10,6),layout='constrained',sharex=True)
    for i,a in enumerate(['q_learning','dqn']):
        for j,t in enumerate(CORE):
            ax=axs[i,j]; d=runs[(runs.agent_type==a)&(runs.training_traffic==t)&runs.test_scenario.isin(CORE)]
            for run,g in d.groupby('run_id'):
                g=g.set_index('test_scenario').reindex(CORE); ax.plot(CORE,g.optimality_gap,marker='o',label=f'Run {run}')
            ax.set_title(label(a,t)); ax.set_ylabel('Reward gap'); ax.grid(alpha=.2)
    axs[0,0].legend(fontsize=8); save(fig,'generalization_seed_variability')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    for t,g in coverage[np.isclose(coverage.landing_probability,coverage.takeoff_probability)].groupby('training_traffic'):
        g=g.sort_values('offered_demand'); ax.errorbar(g.offered_demand*100,g['mean']*100,yerr=g.ci95_half_width*100,marker='o',capsize=3,label=f'{t.title()} training')
    ax.axvline(100,color='0.5',ls=':'); ax.set_xlabel('Expected demand (% capacity)'); ax.set_ylabel('Unseen discretized states (%)'); ax.legend(); ax.grid(alpha=.2); save(fig,'q_learning_state_coverage')
    print('Generalization figures generated successfully.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('results/generalization')); main(p.parse_args().root)
