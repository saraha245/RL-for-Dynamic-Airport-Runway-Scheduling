"""Analyze observed frozen-policy decisions; conditional rates are run-weighted."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEY=['agent_type','training_traffic','test_scenario','run_id']
GROUP=KEY[:-1]
OCC=['empty_system','landing_only','takeoff_only','both_nonempty']
WAIT=['0','1-2','3-4','5-7','8-9','10-14','15-19','20+']
QUEUE=['0','1','2-3','4-7','8-15','16+']
COLORS=['#2563eb','#059669','#64748b']

def summary(df, keys, metrics):
    rows=[]
    for k,g in df.groupby(keys,dropna=False):
        for m in metrics:
            x=g[m].dropna(); n=len(x); mean=x.mean(); sd=x.std(); h=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
            rows.append(dict(zip(keys,k),metric=m,n_runs=n,mean=mean,std=sd,ci95_half_width=h,ci95_lower=mean-h,ci95_upper=mean+h,support=int(g.support.sum())))
    return pd.DataFrame(rows)

def rates(g):
    g=g.copy(); g['support']=g.groupby(KEY+['condition'])['count'].transform('sum')
    g['action_probability']=g['count']/g.support
    return g

def main(root,out):
    d=pd.read_csv(root/'decision_statistics.csv'); s=pd.read_csv(root/'observed_state_actions.csv'); e=pd.read_csv(root/'evaluation_results.csv')
    assert not d.duplicated(KEY+['condition','action']).any()
    all_d=d[d.condition=='all_states'].groupby(KEY)[['count','invalid_count','unnecessary_idle_count']].sum().sort_index()
    expected=e.groupby(KEY)[['decision_steps','invalid_actions','unnecessary_idle_steps']].sum().sort_index(); expected.columns=all_d.columns
    pd.testing.assert_frame_equal(all_d,expected,check_dtype=False)
    pd.testing.assert_frame_equal(d[d.condition.isin(OCC)].groupby(KEY)[all_d.columns.tolist()].sum().sort_index(),all_d,check_dtype=False)
    st=s.assign(invalid_count=s.invalid*s['count'],unnecessary_idle_count=s.unnecessary_idle*s['count']).groupby(KEY)[all_d.columns.tolist()].sum().sort_index()
    pd.testing.assert_frame_equal(st,all_d,check_dtype=False)
    r=rates(d); assert np.allclose(r.groupby(KEY+['condition']).action_probability.sum(),1)
    c=d.groupby(KEY+['condition'],as_index=False)[['count','invalid_count','unnecessary_idle_count']].sum().rename(columns={'count':'support'})
    c['invalid_rate']=c.invalid_count/c.support; c['idle_error_rate']=c.unnecessary_idle_count/c.support
    c['feasible_rate']=1-c.invalid_rate-c.idle_error_rate
    # Occupancy conditions partition decisions; other conditions overlap.
    f=c[c.condition.isin(OCC)].copy(); f['invalid_share']=f.invalid_count/f.groupby(KEY).invalid_count.transform('sum').replace(0,np.nan)
    a=summary(r,GROUP+['condition','action'],['action_probability'])
    cs=summary(c,GROUP+['condition'],['invalid_rate','idle_error_rate','feasible_rate'])
    fs=summary(f,GROUP+['condition'],['invalid_rate','idle_error_rate','feasible_rate','invalid_share'])
    q=s[s.agent_type=='q_learning'].copy(); q['invalid_count']=q.invalid*q['count']; q['idle_count']=q.unnecessary_idle*q['count']
    u=q.groupby(KEY+['unseen'],as_index=False)[['count','invalid_count','idle_count']].sum().rename(columns={'count':'support'}); u['invalid_rate']=u.invalid_count/u.support; u['idle_error_rate']=u.idle_count/u.support
    unseen=q.assign(n=q.unseen*q['count']).groupby(KEY).n.sum().sort_index(); target=e[e.agent_type=='q_learning'].groupby(KEY).unseen_state_steps.sum().sort_index(); assert np.allclose(unseen,target)
    # Observed heatmaps use only both-nonempty states; empty cells stay missing.
    b=s[(s.landing_queue_bin!='0')&(s.takeoff_queue_bin!='0')].copy(); b['land_count']=b['count']*(b.action==0); b['idle_count']=b['count']*(b.action==2)
    def bins(keys):
        z=b.groupby(KEY+keys,as_index=False)[['count','land_count','idle_count']].sum().rename(columns={'count':'support'}); z['land_probability']=z.land_count/z.support; z['idle_probability']=z.idle_count/z.support; return z
    w=bins(['landing_wait_bin','takeoff_wait_bin']); h=bins(['landing_queue_bin','takeoff_queue_bin']); urgency=bins(['landing_wait_bin'])
    tables={'conditional_action_run_means':r,'conditional_action_summary':a,'condition_run_means':c,'condition_summary':cs,'policy_failure_run_means':f,'policy_failure_summary':fs,'unseen_state_errors_run_means':u,'unseen_state_errors_summary':summary(u,GROUP+['unseen'],['invalid_rate','idle_error_rate']),'observed_wait_cells':w,'observed_queue_cells':h,'urgency_response_run_means':urgency,'urgency_response_summary':summary(urgency,GROUP+['landing_wait_bin'],['land_probability'])}
    td=out/'tables'; fd=out/'figures'; td.mkdir(parents=True,exist_ok=True); fd.mkdir(parents=True,exist_ok=True)
    for name,frame in tables.items(): frame.to_csv(td/f'{name}.csv',index=False); print(f'Saved {name}: {len(frame)} rows')
    def save(fig,name):
        fig.tight_layout(); fig.savefig(fd/f'{name}.png',dpi=300); fig.savefig(fd/f'{name}.pdf'); plt.close(fig); print('Saved figure:',name)
    sym=e[np.isclose(e.landing_probability,e.takeoff_probability)][['test_scenario','offered_demand']].drop_duplicates().sort_values('offered_demand'); scenarios=sym.test_scenario.tolist(); x=sym.offered_demand.to_numpy()*100
    policies=[('q_learning','medium'),('dqn','medium'),('q_learning','heavy'),('dqn','heavy')]
    def curve(ax,frame,metric,condition=None,action=None):
        for ag,tr in policies:
            z=frame[(frame.agent_type==ag)&(frame.training_traffic==tr)&(frame.metric==metric)]
            if condition is not None:z=z[z.condition==condition]
            if action is not None:z=z[z.action==action]
            z=z.set_index('test_scenario').reindex(scenarios); color=COLORS[0 if ag=='q_learning' else 1]; label=f'{ag.replace("q_learning","Q-learning").replace("dqn","DQN")} ({tr})'
            ax.errorbar(x,z['mean']*100,yerr=z.ci95_half_width*100,marker='o',ls='-' if tr=='medium' else '--',color=color,label=label,capsize=2)
        ax.axvline(100,color='gray',ls=':'); ax.set_xlabel('Expected demand (% capacity)'); ax.set_ylabel('Percent'); ax.grid(alpha=.2)
    fig,ax=plt.subplots(figsize=(7,4)); curve(ax,a,'action_probability','empty_system',2); ax.set_title('Correct IDLE selection when both queues are empty'); ax.legend(fontsize=8); save(fig,'empty_queue_behavior')
    fig,axes=plt.subplots(1,2,figsize=(11,4));
    for ax,cond,act in zip(axes,OCC[1:3],[0,1]):curve(ax,a,'action_probability',cond,act); ax.set_title(cond.replace('_',' '))
    axes[0].legend(fontsize=8); save(fig,'single_queue_feasibility')
    fig,axes=plt.subplots(1,2,figsize=(11,4));
    for ax,cond in zip(axes,['urgent_both_nonempty','departure_backlog_both_nonempty']):curve(ax,a,'action_probability',cond,0); ax.set_title(cond.replace('_',' '))
    axes[0].legend(fontsize=8); save(fig,'conditional_action_probabilities')
    fig,ax=plt.subplots(figsize=(8,4)); z=f[(f.agent_type=='dqn')&(f.training_traffic=='heavy')]; p=z.groupby(['test_scenario','condition']).invalid_count.sum().unstack().reindex(scenarios).fillna(0); p.plot.bar(stacked=True,ax=ax); ax.set_xticklabels([f'{v:.0f}%' for v in x],rotation=0); ax.set_ylabel('Invalid decisions across 3 runs'); ax.set_title('Heavy-trained DQN: invalid decision decomposition'); save(fig,'invalid_action_decomposition')
    fig,ax=plt.subplots(figsize=(7,4)); curve(ax,a,'action_probability','departure_backlog_both_nonempty',1); ax.set_title('Takeoff selection with departure backlog and both queues occupied'); ax.legend(fontsize=8); save(fig,'departure_backlog_response')
    fig,ax=plt.subplots(figsize=(8,4));
    for ag,tr in policies:
        z=tables['urgency_response_summary']; z=z[(z.agent_type==ag)&(z.training_traffic==tr)&(z.test_scenario=='heavy')].set_index('landing_wait_bin').reindex(WAIT); ax.plot(WAIT,z['mean']*100,marker='o',label=f'{ag} {tr}')
    ax.set_ylabel('LAND probability (%)'); ax.set_xlabel('Longest arrival wait (steps)'); ax.set_title('Observed urgency response, heavy test traffic'); ax.legend(fontsize=8); save(fig,'urgency_response')
    for frame,keys,order,name,metric in [(w,['landing_wait_bin','takeoff_wait_bin'],WAIT,'observed_policy_heatmaps','land_probability'),(h,['landing_queue_bin','takeoff_queue_bin'],QUEUE[1:],'observed_state_occupancy','support')]:
        fig,axes=plt.subplots(2,2,figsize=(10,8));
        for ax,(ag,tr) in zip(axes.flat,policies):
            z=frame[(frame.agent_type==ag)&(frame.training_traffic==tr)&(frame.test_scenario=='heavy')]; p=z.groupby(keys)[metric].agg('mean' if metric!='support' else 'sum').unstack().reindex(index=order,columns=order); vals=p.to_numpy(); vals=np.log10(1+vals) if metric=='support' else vals; im=ax.imshow(vals,origin='lower',vmin=0,vmax=1 if metric!='support' else 5,cmap='viridis'); ax.set_xticks(range(len(order)),order,rotation=45); ax.set_yticks(range(len(order)),order); ax.set_xlabel('Takeoff'); ax.set_ylabel('Landing'); ax.set_title(f'{ag} {tr}'); fig.colorbar(im,ax=ax,label='log10(1 + count)' if metric=='support' else 'LAND probability')
        save(fig,name)
    fig,ax=plt.subplots(figsize=(8,4)); z=u.groupby(['training_traffic','unseen'])[['invalid_count','support']].sum(); z['rate']=100*z.invalid_count/z.support; z.rate.unstack().plot.bar(ax=ax); ax.set_ylabel('Invalid decisions (%)'); ax.set_title('Q-learning: pooled descriptive rates by state coverage'); ax.tick_params(axis='x',rotation=0); save(fig,'unseen_state_errors')
    print('\nAll policy analysis checks passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('results/generalization')); p.add_argument('--out',type=Path,default=Path('results/policy_analysis')); a=p.parse_args(); main(a.root,a.out)
