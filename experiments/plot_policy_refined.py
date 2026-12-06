"""Publication views of existing policy statistics; no simulation or retraining."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

POLICIES=[('q_learning','medium'),('dqn','medium'),('q_learning','heavy'),('dqn','heavy')]
SCENARIOS=['symmetric_020','low','symmetric_060','medium','critical','heavy','symmetric_140','symmetric_160']
WAIT=['0','1-2','3-4','5-7','8-9','10-14','15-19','20+']
QUEUE=['1','2-3','4-7','8-15','16+']

def label(a,t): return ('Q-learning' if a=='q_learning' else 'DQN')+' / '+t+' trained'
def subset(d,a,t): return d[(d.agent_type==a)&(d.training_traffic==t)]
def main(root):
    td=root/'tables'; out=root/'publication_figures'; out.mkdir(parents=True,exist_ok=True)
    read=lambda n:pd.read_csv(td/f'{n}.csv')
    actions=read('conditional_action_run_means'); urgency=read('urgency_response_run_means'); wait=read('observed_wait_cells'); queue=read('observed_queue_cells'); unseen=read('unseen_state_errors_run_means')
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        for ext in ['png','pdf']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig); print('Saved:',name)
    def curves(name,conditions,title):
        fig,axs=plt.subplots(len(conditions),4,figsize=(15,3.2*len(conditions)),squeeze=False,layout='constrained')
        for i,(cond,act,desc) in enumerate(conditions):
            for j,(a,t) in enumerate(POLICIES):
                ax=axs[i,j]; z=subset(actions,a,t); z=z[(z.condition==cond)&(z.action==act)]; color='#2563eb' if a=='q_learning' else '#059669'
                means=[]
                for k,s in enumerate(SCENARIOS):
                    g=z[z.test_scenario==s]; v=g.action_probability.to_numpy()*100; means.append(v.mean() if len(v) else np.nan)
                    ax.scatter(k+np.linspace(-.12,.12,len(v)),v,facecolors='none',edgecolors=color,s=25)
                    ax.text(k,-.13,f'{len(v)}/{int(g.support.sum()):,}',transform=ax.get_xaxis_transform(),ha='center',fontsize=6,rotation=45)
                ax.plot(range(8),means,color=color,marker='D',ms=3); ax.set_ylim(-4,104); ax.set_xticks(range(8),[str(x) for x in range(20,161,20)],fontsize=8); ax.grid(alpha=.2); ax.axvline(4,color='gray',ls=':'); ax.set_title(label(a,t),fontsize=10); ax.set_ylabel(desc+' (%)' if j==0 else ''); ax.set_xlabel('Demand (% capacity)',labelpad=25)
        fig.suptitle(title+'\nOpen circles: runs; diamonds: run mean; below ticks: runs / decisions (0 = no support)',fontsize=12); save(fig,name)
    curves('single_queue_feasibility_detail',[('landing_only',0,'Correct LAND'),('takeoff_only',1,'Correct TAKEOFF')],'Single-queue scheduling feasibility')
    curves('conditional_actions_detail',[('urgent_both_nonempty',0,'LAND, urgent'),('near_urgency_both_nonempty',0,'LAND, near urgent'),('departure_backlog_both_nonempty',0,'LAND, backlog')],'Conditional scheduling preferences')
    curves('departure_backlog_detail',[('departure_backlog_both_nonempty',1,'TAKEOFF')],'Departure backlog response (both queues occupied)')
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,(a,t) in zip(axs.flat,POLICIES):
        z=subset(urgency,a,t); z=z[z.test_scenario=='heavy']; means=[]; color='#2563eb' if a=='q_learning' else '#059669'
        for k,b in enumerate(WAIT):
            g=z[z.landing_wait_bin==b]; v=g.land_probability.to_numpy()*100; means.append(v.mean() if len(v) else np.nan); ax.scatter(k+np.linspace(-.12,.12,len(v)),v,facecolors='none',edgecolors=color); ax.text(k,-.13,f'{len(v)}/{int(g.support.sum()):,}',transform=ax.get_xaxis_transform(),ha='center',fontsize=8,rotation=35)
        ax.plot(range(8),means,color=color,marker='D',ms=4); ax.axvline(4.5,ls='--',color='#d97706'); ax.set_ylim(-4,104); ax.set_xticks(range(8),WAIT); ax.set_title(label(a,t)); ax.set_ylabel('LAND (%)'); ax.set_xlabel('Longest arrival wait (min)',labelpad=26); ax.grid(alpha=.2)
    fig.suptitle('Observed urgency response: heavy test traffic\nOpen circles: runs; diamonds: mean; below ticks: runs / decisions'); save(fig,'urgency_response_detail')
    def heat(frame,bins,order,name,prob):
        fig,axs=plt.subplots(2,2,figsize=(11,9),layout='constrained'); cmap=plt.get_cmap('viridis').copy(); cmap.set_bad('#dddddd'); matrices=[]
        for a,t in POLICIES:
            z=subset(frame,a,t); z=z[z.test_scenario=='heavy']; g=z.groupby(bins); counts=g.support.sum().unstack().reindex(index=order,columns=order); values=g.land_probability.mean().unstack().reindex(index=order,columns=order) if prob else counts; matrices.append((values,counts))
        vmax=max(np.nanmax(c.to_numpy()) for _,c in matrices)
        for ax,(a,t),(v,c) in zip(axs.flat,POLICIES,matrices):
            im=ax.imshow(v,origin='lower',cmap=cmap,**({'vmin':0,'vmax':1} if prob else {'norm':LogNorm(vmin=1,vmax=vmax)})); ax.set_xticks(range(len(order)),order); ax.set_yticks(range(len(order)),order); ax.set_title(label(a,t)); ax.set_xlabel('Takeoff '+('wait (min)' if prob else 'queue size')); ax.set_ylabel('Landing '+('wait (min)' if prob else 'queue size'))
            for i in range(len(order)):
                for j in range(len(order)):
                    n=c.iloc[i,j]; val=v.iloc[i,j]
                    if pd.notna(n):
                        txt=f'{val:.0%}\n{int(n):,}' if prob else f'{int(n):,}'; scaled=val if prob else np.log(max(val,1))/np.log(vmax); ax.text(j,i,txt,ha='center',va='center',fontsize=6.5,color='black' if scaled>.55 else 'white')
            if prob: ax.axhline(4.5,color='#f59e0b',ls='--',lw=1.5)
        fig.colorbar(im,ax=axs.ravel().tolist(),label='Mean LAND probability' if prob else 'Observed decisions (log scale)',shrink=.8); fig.suptitle(('Observed LAND preference (run mean; count below)' if prob else 'Observed queue-state support (pooled counts)')+'\nHeavy test traffic, both queues occupied; gray = unobserved'); save(fig,name)
    heat(wait,['landing_wait_bin','takeoff_wait_bin'],WAIT,'observed_policy_heatmaps_detail',True)
    heat(queue,['landing_queue_bin','takeoff_queue_bin'],QUEUE,'observed_state_support',False)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained'); z=unseen.groupby(['training_traffic','unseen'])[['support','invalid_count','idle_count']].sum()
    for ax,metric,title in zip(axs,['invalid_count','idle_count'],['Invalid actions','Unnecessary idling']):
        for i,t in enumerate(['low','medium','heavy']):
            for j,u in enumerate([0.0,1.0]):
                if (t,u) not in z.index: continue
                g=z.loc[t,u]; x=i+(j-.5)*.35; rate=100*g[metric]/g.support; ax.bar(x,rate,width=.32,color=['#64748b','#d97706'][j],label=['Seen','Unseen'][j] if i==0 else None); ax.annotate(f'{rate:.2f}%\n{int(g[metric]):,}/{int(g.support):,}',(x,rate),xytext=(0,4),textcoords='offset points',ha='center',fontsize=8)
        ax.set_xticks(range(3),['Low','Medium','Heavy']); ax.set_xlabel('Training traffic'); ax.set_ylabel('Error rate (%)'); ax.set_title(title); ax.set_ylim(0,max(1,ax.get_ylim()[1])*1.25); ax.legend(); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Q-learning state coverage and errors\nPooled descriptive rates across evaluated conditions; labels: errors / decisions'); save(fig,'unseen_state_errors_detail')
    assert all((out/f'{n}.{e}').stat().st_size>0 for n in ['single_queue_feasibility_detail','conditional_actions_detail','departure_backlog_detail','urgency_response_detail','observed_policy_heatmaps_detail','observed_state_support','unseen_state_errors_detail'] for e in ['png','pdf']); print('All seven refined figure pairs generated.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('results/policy_analysis')); main(p.parse_args().root)
