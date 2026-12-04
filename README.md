# Reinforcement Learning for Dynamic Airport Runway Scheduling

CSCE 642 - Deep Reinforcement Learning Course Project

## Project Overview

This project investigates reinforcement learning for dynamic airport runway scheduling. A custom Gymnasium environment simulates a single runway shared by arriving and departing aircraft under stochastic traffic conditions.

## Planned Algorithms

- First-Come-First-Served (FCFS)
- Landing-Priority Heuristic
- Tabular Q-Learning
- Deep Q-Network (DQN)

## Installation

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Evaluation

The scheduling algorithms will be evaluated under different traffic conditions using waiting time, runway throughput, urgent-aircraft delay, and cumulative reward.

## References and Attribution

See REFERENCES.md for research references and external code attribution.

## Project Status

Currently under development.

