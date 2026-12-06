# Reinforcement Learning for Dynamic Airport Runway Scheduling

**Sarah Ahmed and Mahika Peri** · CSCE 642 — Deep Reinforcement Learning · Texas A&M University

## Overview

This project investigates whether reinforcement learning (RL) can learn effective scheduling policies for a single airport runway shared by arriving and departing aircraft. A custom Gymnasium simulator generates stochastic traffic, maintains aircraft queues, and rewards completed operations while penalizing congestion, urgent arrival delay and invalid actions. We compare First-Come, First-Served (FCFS), Landing Priority, tabular Q-learning and Deep Q-Network (DQN).

The project is a research simulation, not an operational air traffic control system. Dynamic scheduling refers to changing queues and decisions; traffic probabilities are stationary within each episode.

### Main findings

- Both RL methods nearly match the reward-optimal Landing Priority baseline under low and medium demand.
- Under heavy demand, Q-learning and DQN substantially improve urgency-sensitive reward over FCFS, reducing urgent delay by approximately 97.9% and 99.4%, respectively.
- Landing Priority remains optimal for the implemented reward and traffic model. RL offers a different arrival/departure service tradeoff, not a universal improvement over heuristics.
- Medium-trained Q-learning transfers particularly well across the tested traffic distributions. Heavy-trained DQN exhibits substantial invalid-action failures when transferred to lighter traffic.
- The repository includes 18 final trained models, 13,500 formal evaluation episodes, 600 tuning validation episodes, 73 figures in PNG and PDF formats, and 61 automated tests.

## Quick start

### Requirements and installation

Tested on Ubuntu under Windows Subsystem for Linux (WSL), Python 3.12.3, CPU-only PyTorch. No GPU or graphical desktop is required. Allow several GB of free disk space for dependencies and installation caches.

```bash
git clone https://github.com/saraha245/RL-for-Dynamic-Airport-Runway-Scheduling.git
cd RL-for-Dynamic-Airport-Runway-Scheduling
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m pip check
python main.py test
```

If Python's venv support is missing on Ubuntu, install the appropriate `python3.12-venv` package first. The exact lock file records the experimental environment; availability of these wheels on other platforms may vary. For a flexible installation, install CPU PyTorch from the same index without the version pin, then run `python -m pip install -r requirements.txt`. Flexible versions have not been exhaustively tested.

| Dependency | Tested version |
|---|---|
| Gymnasium | 1.4.0 |
| NumPy | 2.5.5 |
| PyTorch | 2.15.0+cpu |
| pandas | 3.1.2 |
| Matplotlib | 3.11.2 |
| SciPy | 1.18.1 |
| pytest | 9.2.0 |

### Run the executable

```bash
python main.py --help
python main.py demo --agent fcfs --traffic medium --steps 20
python main.py demo --agent landing_priority --traffic heavy --steps 20
python main.py demo --agent q_learning --traffic medium --training-seed 42 --steps 20
python main.py demo --agent dqn --traffic heavy --training-seed 42 --steps 20
```

On Linux/WSL, `chmod +x main.py` followed by `./main.py --help` also works. Run from the project root. Demonstrations use the included pretrained models, do not retrain, and do not write research outputs. The default demonstration seed is 90000; use `--seed` to change it. Queue lengths printed alongside an action are **post-transition** lengths, including new traffic. An invalid action may therefore appear alongside a newly nonempty queue.

### Evaluate pretrained agents

```bash
python main.py evaluate --agent all --traffic medium --training-seed 42 --episodes 5 --evaluation-seed 91000
```

This produces a separate evaluation CSV under `results/evaluation/`. It does not replace `all_evaluation_results.csv`. Only load model files from trusted sources: Q-learning uses pickle serialization.

## Environment and problem formulation

The simulator has one runway, 200 one-minute decision steps per episode, empty initial queues, and independent Bernoulli arrival and departure generation. Each queue is FIFO; at most one aircraft can be served per step. The underlying queue simulator defines a sequential decision process; the aggregated observation does not necessarily contain all information needed for a fully Markov state.

The six observation features are landing queue length, takeoff queue length, longest landing wait, longest takeoff wait, number of urgent arrivals, and longest urgent arrival wait. An arriving aircraft becomes urgent at a waiting time of 10 steps. This is an abstract priority threshold, not a fuel or safety model.

| Action | ID | Meaning |
|---|---:|---|
| LAND | 0 | Serve the first arriving aircraft |
| TAKEOFF | 1 | Serve the first departing aircraft |
| IDLE | 2 | Do not serve an aircraft |

An attempted LAND or TAKEOFF with an empty corresponding queue is invalid. Each transition executes the action, increments the waiting times of remaining aircraft, computes reward and delay, then generates new traffic for the next decision. Episodes end by time-limit truncation rather than natural termination.

The immediate reward is

`r = 2C - 0.1N - 0.5U - I`

where C is the completed-operation indicator, N is the total remaining queue size after service, U is the number of urgent arrivals still waiting after wait increments, and I is the invalid-action indicator. IDLE is not separately penalized, but unnecessary idling incurs congestion and opportunity costs.

| Traffic | Arrival probability | Departure probability | Expected demand / capacity |
|---|---:|---:|---:|
| Low | 0.2 | 0.2 | 40% |
| Medium | 0.4 | 0.4 | 80% |
| Heavy | 0.6 | 0.6 | 120% |

Heavy demand deliberately exceeds nominal capacity. The simulator does not model wake turbulence separation, runway configuration changes, weather, aircraft types or actual aviation safety constraints.

## Scheduling algorithms

- **FCFS:** serves the queue with the longest waiting head aircraft, breaking ties in favor of landing; idles only when both queues are empty.
- **Landing Priority:** serves arrivals whenever available, otherwise departures, otherwise idles.
- **Q-learning:** tabular off-policy TD control with discretized queue and waiting-time features, epsilon-greedy exploration and greedy evaluation. The redundant sixth observation feature is omitted from the table key.
- **DQN:** a 6–64–64–3 fully connected ReLU network, log-scaled observations, experience replay, target network, Adam optimizer, Huber loss and gradient clipping. Evaluation is greedy. Neither RL agent uses action masking; infeasible decisions are observable policy failures.

| Hyperparameter | Q-learning | DQN |
|---|---:|---:|
| Training episodes | 2,000 | 500 |
| Learning rate | 0.1 | 0.001 |
| Discount factor | 0.90 | 0.95 |
| Initial epsilon | 1.0 | 1.0 |
| Minimum epsilon | 0.05 | 0.05 |
| Epsilon decay per episode | 0.995 | 0.99 |
| Replay capacity | — | 50,000 |
| Batch size | — | 64 |
| Learning starts (steps) | — | 1,000 |
| Training frequency (steps) | — | 4 |
| Target update frequency (steps) | — | 500 |
| Maximum gradient norm | — | 10 |

Both learning methods bootstrap at time-limit truncation. The training budgets differ; performance comparisons do not establish equal-budget sample efficiency.

## Command-line reference

| Command | Purpose |
|---|---|
| `python main.py demo` | Read-only scheduling demonstration |
| `python main.py train` | Exploratory training in `results/exploratory/` |
| `python main.py evaluate` | Evaluate baseline or final pretrained agents |
| `python main.py tune` | Hyperparameter sensitivity analysis |
| `python main.py experiment` | Controlled training and evaluation |
| `python main.py analyze` | Original statistical analysis |
| `python main.py plot` | Original figures |
| `python main.py advanced` | Advanced statistics and figures |
| `python main.py generalization` | Frozen-policy transfer evaluation |
| `python main.py generalization-analysis` | Transfer statistics and figures |
| `python main.py policy` | Observational policy analysis and figures |
| `python main.py test` | Automated test suite |

Use `--help` on individual commands to inspect their arguments. Individual experiment modules can also be invoked with `python -m experiments.<module>`.

### Exploratory training

```bash
python main.py train --agent q_learning --traffic medium --episodes 2000 --seed 90000
python main.py train --agent dqn --traffic medium --episodes 500 --seed 90000
```

These commands write weights and histories to `results/exploratory/models/` and `results/exploratory/training/`, protecting the final research models. Repeating an identical exploratory configuration can replace its previous exploratory files. The demo and evaluate commands load final models from `models/`, not exploratory models.

## Experimental methodology and reproduction

**Warning:** the research commands below regenerate their corresponding outputs. Use a separate working copy if preserving the submitted results. The included models and CSVs allow inspection without rerunning training.

### Hyperparameter selection

A one-factor-at-a-time search compared five candidates per algorithm in medium and heavy traffic. The original discount was 0.99; alternatives were 0.95 and 0.90. Q-learning learning rates were 0.05, 0.1 and 0.2; DQN rates were 0.0005, 0.001 and 0.003. Each candidate was trained using seed 40000 and evaluated on 30 matched validation episodes starting at seed 70000. There were 20 training jobs and 600 validation episodes. Selection used mean reward improvement relative to the original candidate, equally weighting the two traffic conditions. This is exploratory tuning, not a global optimization or independent multi-seed tuning study.

The selected Q-learning discount of 0.90 improved heavy-traffic validation reward by 16.68; DQN's selected discount of 0.95 improved it by 67.10. Both retained their original learning rates.

```bash
python main.py tune --seeds 1
```

![Hyperparameter tuning](results/figures/hyperparameter_tuning.png)

### Controlled experiments

Three independent training seeds (42, 20000, 23000) were used for each RL algorithm and each of the three traffic scenarios, yielding 18 final models. Each run evaluated all four algorithms on 50 matched traffic realizations, with evaluation seed blocks starting at 100000, 101000 and 102000. This gives 1,800 evaluation episodes and 4.5 million final training interactions. Evaluation uses frozen greedy policies.

```bash
python main.py experiment --runs 3 --evaluation-episodes 50
python main.py analyze
python main.py plot
python main.py advanced
```

The experiment runner can reuse matching saved models and training histories. Use `--force-retrain` only in a separate working copy when deliberately regenerating final models.

### Statistical analysis

Primary summaries first average episodes within each run and then calculate the mean, sample standard deviation and Student-t 95% confidence interval across three run means. Paired comparisons use matched run-level differences. Tests are exploratory and unadjusted for multiple comparisons; with three runs, uncertainty estimates are limited. Pooled episode distributions and tail statistics are descriptive rather than independent training replications.

### Primary results

Mean values across the three runs (150 episodes per algorithm and traffic condition):

| Traffic | Agent | Reward | Queue delay | Urgent delay | Throughput |
|---|---|---:|---:|---:|---:|
| Low | FCFS | 157.660 | 13.000 | 0 | 0.397 |
| Low | Landing Priority | 157.660 | 13.000 | 0 | 0.397 |
| Low | Q-learning | 156.283 | 25.707 | 0 | 0.397 |
| Low | DQN | 157.660 | 13.000 | 0 | 0.397 |
| Medium | FCFS | 301.947 | 153.993 | 0 | 0.793 |
| Medium | Landing Priority | 301.947 | 153.993 | 0 | 0.793 |
| Medium | Q-learning | 301.914 | 153.993 | 0.067 | 0.793 |
| Medium | DQN | 301.941 | 153.993 | 0.013 | 0.793 |
| Heavy | FCFS | -575.312 | 4116.153 | 1120.513 | 0.991 |
| Heavy | Landing Priority | -15.055 | 4116.153 | 0 | 0.991 |
| Heavy | Q-learning | -30.990 | 4149.933 | 24.047 | 0.990 |
| Heavy | DQN | -33.367 | 4219.373 | 6.740 | 0.987 |

Queue and urgent delay are cumulative aircraft-step counts; throughput is completed operations per decision step. Mean waiting times count completed aircraft only, so unfinished aircraft must be considered when interpreting congestion and fairness.

![Reward comparison](results/figures/reward_comparison.png)

Heavy-traffic reward (mean ± 95% CI half-width): FCFS -575.31 ± 151.19; Landing Priority -15.06 ± 47.22; Q-learning -30.99 ± 44.42; DQN -33.37 ± 13.69. Paired heavy-traffic improvements over FCFS were 544.32 for Q-learning (p = 0.0022) and 541.94 for DQN (p = 0.0036). These improvements are driven primarily by urgent arrival delay rather than reductions in total queue delay.

### Advanced analysis and optimality

Under the simulator assumptions, Landing Priority is a pathwise upper bound on undiscounted reward: it serves every available arrival immediately (at most one new arrival per step), is work-conserving, incurs no invalid actions, and minimizes aggregate backlog for a fixed traffic realization. It therefore eliminates urgent arrival delay while maximizing service and minimizing queue penalties. This is specific to the implemented reward and transition model.

Under heavy traffic, Q-learning and DQN close approximately 97.2% and 96.7% of FCFS's mean reward gap to Landing Priority. Their mean departure waits are approximately 28.57 and 28.61 steps, compared with 34.41 for Landing Priority, but their arrival waits and urgent delays are higher. This illustrates a service tradeoff rather than dominance.

![Arrival/departure tradeoff](results/advanced/figures/arrival_departure_tradeoff.png)

Advanced outputs include reward decomposition, optimality gaps, empirical distributions, tail probabilities, completion equity, remaining queues, policy error frequencies and training variability.

## Generalization and robustness

Frozen policies are tested on 12 stationary traffic distributions: eight symmetric demand levels from 20% to 160% of capacity, plus arrival- and departure-dominant traffic at 80% and 120% of capacity. All three training regimes are tested on the three core conditions; medium- and heavy-trained policies are additionally tested on the nine supplementary conditions. Baselines are evaluated once per condition and run. Three runs of 50 episodes per policy-condition combination produce 11,700 episodes across 234 evaluation jobs. Fresh evaluation seed blocks start at 200000, 201000 and 202000. No retraining is performed.

```bash
python main.py generalization --runs 3 --episodes 50
python main.py generalization-analysis
```

Mean reward gap to Landing Priority, averaged equally across all 12 conditions:

| Training traffic | Q-learning | DQN |
|---|---:|---:|
| Medium | 1.796 | 10.166 |
| Heavy | 11.158 | 67.591 |

Lower gaps are better. Low-trained policies are excluded from this aggregate because they were evaluated on only three conditions. Medium-trained Q-learning shows the strongest average transfer in this study. Heavy-trained DQN has a mean gap of 166.463 at 20% demand and frequently attempts infeasible actions. Variability across runs is substantial, particularly for DQN; these results do not establish universal superiority of tabular methods.

![Cross-traffic optimality](results/generalization/publication_figures/cross_traffic_optimality_detail.png)

## Observational policy interpretability

```bash
python main.py policy
```

The analysis uses states actually visited during generalization evaluation. It examines conditional action frequencies, empty-queue and single-queue behavior, urgency response, departure backlog response, invalid-action decomposition, state occupancy and unseen tabular states. Conditional frequencies use the number of observed decisions in each condition; overlapping conditions are not additive. Unobserved conditions are not treated as zero-probability actions.

All three heavy-trained DQN models fail to select IDLE at observed empty states. At 20% demand, these models collectively produce 23,953 invalid decisions out of 30,000 steps (79.84%). This is a concrete distribution-shift failure. Observational action frequencies are not controlled counterfactual policy probes and cannot establish causal explanations.

![Single-queue feasibility](results/policy_analysis/publication_figures/single_queue_feasibility_detail.png)

## Repository and output guide

| Path | Contents |
|---|---|
| `main.py` | Unified executable |
| `config.py` | Environment, training, tuning and experiment configurations |
| `agents/` | Four scheduling agents |
| `environments/` | Gymnasium simulator |
| `experiments/` | Training, evaluation, analysis and plotting modules |
| `models/` | 18 final model files and metadata |
| `tests/` | Environment and agent tests |
| `results/training/` | Final training histories |
| `results/evaluation/` | Controlled episode results, run means, confidence intervals, paired comparisons |
| `results/tuning/` | Tuning validation data, candidate summaries and selected parameters |
| `results/figures/` | Seven original figures |
| `results/advanced/` | Advanced tables, 17 figures and 10 refined figures |
| `results/generalization/` | Transfer episode data, decision counts, state-action counts, tables, 23 figures |
| `results/policy_analysis/` | Conditional policy statistics and 16 figures |
| `requirements.txt` | Flexible dependencies |
| `requirements-lock.txt` | Exact experimental dependencies |
| `REFERENCES.md` | Research references and attribution |

Key machine-readable results include `results/evaluation/all_evaluation_results.csv`, `results/evaluation/summary_statistics.csv`, `results/evaluation/paired_comparisons.csv`, `results/tuning/selected_parameters.csv`, `results/advanced/tables/optimality_summary.csv`, `results/generalization/tables/robustness_rankings.csv` and `results/policy_analysis/tables/condition_summary.csv`. Figures are provided in both PNG and PDF formats. Intermediate tuning checkpoints, preliminary runs, smoke tests, exploratory training and local logs are not required for the final repository.

## Testing and reproducibility

```bash
python main.py test
python -m compileall -q agents environments experiments tests config.py main.py
python -m pip check
```

The existing test suite contains 61 tests covering environment behavior, baselines, Q-learning, DQN, serialization and learning smoke tests. The executable has also been tested with all four demonstrations, exploratory training and matched evaluation. The lock file matches the original environment's `pip freeze`. A fresh installation should be verified separately; random seeds and pinned dependencies improve reproducibility but do not guarantee bitwise-identical results across platforms.

## Limitations and future work

The simulator uses simplified independent Bernoulli traffic, fixed episode lengths, a single runway, FIFO queues, an abstract urgency threshold and a fixed reward. Aggregated observations omit detailed queue histories. The reward favors arrivals and does not directly enforce departure fairness. Heavy traffic leaves unfinished aircraft, limiting interpretation of completed-aircraft waiting times. RL policies can choose invalid actions; this is not a safety-certified scheduler. Tuning used one training seed, final inference uses only three runs, and the two algorithms have unequal training budgets. Generalization is across stationary distributions rather than within-episode demand changes.

Future work could consider time-varying demand and congestion recovery, multiple runways, realistic separation and aircraft constraints, action masking, fairness-aware objectives and larger independent training-seed studies. These extensions were not evaluated in the submitted experiments.

## References and attribution

See [REFERENCES.md](REFERENCES.md) for academic references and code attribution. The project uses Gymnasium and PyTorch and draws on standard Q-learning and DQN algorithms and CSCE 642 course material. The simulator and experiment pipeline are project-specific implementations. Course assignment solutions are not distributed as part of this repository.

## Authors

Sarah Ahmed and Mahika Peri — Texas A&M University, CSCE 642 Deep Reinforcement Learning.
