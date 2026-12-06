"""Run-level statistical analysis of frozen-policy supplementary evaluations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

KEYS = ['agent','agent_type','training_traffic','test_scenario','landing_probability','takeoff_probability','offered_demand']
CORE = ['low','medium','heavy']
METRICS = ['total_reward','optimality_gap','optimal_episode','reward_difference_fcfs','total_queue_delay','additional_queue_delay','total_urgent_delay','additional_urgent_delay','throughput','completion_rate','landing_completion_rate','takeoff_completion_rate','absolute_completion_rate_gap','average_wait','average_landing_wait','average_takeoff_wait','max_wait','remaining_aircraft','invalid_actions','unnecessary_idle_steps','invalid_action_rate','unnecessary_idle_rate','has_invalid_action','has_unnecessary_idle','zero_urgent_delay','unseen_state_rate']
PAIR_METRICS = ['optimality_gap','total_reward','total_queue_delay','total_urgent_delay','completion_rate','absolute_completion_rate_gap','invalid_action_rate','unnecessary_idle_rate']

def estimate(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = x.mean() if n else np.nan
    sd = x.std(ddof=1) if n > 1 else np.nan
    half = stats.t.ppf(.975,n-1)*sd/np.sqrt(n) if n > 1 else np.nan
    return dict(n_runs=n,mean=mean,std=sd,ci95_half_width=half,ci95_lower=mean-half,ci95_upper=mean+half)

def summarize(frame, keys, metrics):
    records=[]
    for group, g in frame.groupby(keys,sort=False,dropna=False):
        for metric in metrics:
            records.append(dict(zip(keys,group),metric=metric,**estimate(g[metric])))
    return pd.DataFrame(records)

def paired(run):
    records=[]
    for scenario,g in run.groupby('test_scenario'):
        policies=list(g.groupby(['agent_type','training_traffic']))
        for i,(a,x) in enumerate(policies):
            for b,y in policies[i+1:]:
                # Same algorithm across training conditions, or different RL algorithms at same training condition.
                if 'baseline' in (a[1],b[1]) or not (a[0]==b[0] or a[1]==b[1]):
                    continue
                m=x.merge(y,on='run_id',suffixes=('_a','_b'),validate='one_to_one')
                for metric in PAIR_METRICS:
                    d=(m[metric+'_a']-m[metric+'_b']).to_numpy(copy=True)
                    d=d[np.isfinite(d)]; d[np.isclose(d,0,atol=1e-9,rtol=0)]=0
                    e=estimate(d)
                    p=stats.ttest_1samp(d,0).pvalue if len(d)>1 and e['std']>1e-12 else np.nan
                    records.append(dict(test_scenario=scenario,agent_a=a[0],training_a=a[1],agent_b=b[0],training_b=b[1],metric=metric,p_value=p,**e))
    return pd.DataFrame(records)

def main(root):
    df=pd.read_csv(root/'evaluation_results.csv')
    decisions=pd.read_csv(root/'decision_statistics.csv')
    states=pd.read_csv(root/'observed_state_actions.csv')
    assert len(df)==11700
    assert not df.duplicated(KEYS+['run_id','evaluation_seed']).any()
    assert (df.groupby(KEYS+['run_id']).size()==50).all()
    assert (df.groupby(KEYS).run_id.nunique()==3).all()
    assert df.groupby(['test_scenario','run_id','evaluation_seed'])[['total_arrivals','total_departures']].nunique().eq(1).all().all()
    assert (df.optimality_gap>=0).all()
    assert decisions.loc[decisions.condition=='all_states','count'].sum()==states['count'].sum()==df.decision_steps.sum()
    # Completed-aircraft waiting averages are undefined if none of that class completed.
    for metric,count in [('average_wait','completed_operations'),('average_landing_wait','completed_landings'),('average_takeoff_wait','completed_takeoffs')]:
        df.loc[df[count]==0,metric]=np.nan
    run=df.groupby(KEYS+['run_id'],as_index=False)[METRICS].mean()
    summary=summarize(run,KEYS,METRICS)
    cross=summary[summary.test_scenario.isin(CORE)].copy()
    symmetric=summary[np.isclose(summary.landing_probability,summary.takeoff_probability)].copy()
    asymmetric=summary[summary.offered_demand.isin([.8,1.2])].copy()
    # Compare policies on identical sets of conditions only.
    gap=run[run.training_traffic.isin(['medium','heavy'])].pivot(index=['agent_type','training_traffic','run_id'],columns='test_scenario',values='optimality_gap')
    assert gap.shape==(12,12) and not gap.isna().any().any()
    robust=gap.assign(mean_gap=gap.mean(axis=1),worst_gap=gap.max(axis=1)).reset_index()
    rankings=summarize(robust,['agent_type','training_traffic'],['mean_gap','worst_gap'])
    # Also report worst condition mean, distinct from mean of run-specific maxima.
    worst=gap.groupby(level=[0,1]).mean().max(axis=1).rename('worst_condition_mean').reset_index()
    rankings=rankings.merge(worst,on=['agent_type','training_traffic'])
    coverage=summary[(summary.agent_type=='q_learning') & (summary.metric=='unseen_state_rate')]
    out=root/'tables';out.mkdir(parents=True,exist_ok=True)
    outputs={'generalization_run_means':run,'generalization_summary':summary,'cross_traffic_summary':cross,'paired_transfer_comparisons':paired(run),'demand_sensitivity':symmetric,'asymmetric_demand_summary':asymmetric,'robustness_rankings':rankings,'robustness_run_means':robust,'state_coverage_summary':coverage}
    for name,data in outputs.items():
        data.to_csv(out/f'{name}.csv',index=False);print(f'Saved {name}.csv: {len(data)} rows')
    print('\nCross-traffic mean optimality gaps:')
    print(cross[(cross.metric=='optimality_gap') & (cross.training_traffic!='baseline')].pivot(index=['agent_type','training_traffic'],columns='test_scenario',values='mean').reindex(columns=CORE).round(3).to_string())
    print('\nRobustness across all 12 conditions:')
    print(rankings[['agent_type','training_traffic','metric','mean','ci95_half_width','worst_condition_mean']].round(3).to_string(index=False))
    print('\nAll statistical analysis checks passed.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('results/generalization'))
    main(parser.parse_args().root)
