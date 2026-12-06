#!/usr/bin/env python3
"""Command-line entry point for the runway scheduling research project."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
AGENTS = ('fcfs', 'landing_priority', 'q_learning', 'dqn')
TRAFFIC = ('low', 'medium', 'heavy')
MODULES = {
    'evaluate': ['evaluate'],
    'tune': ['tune_hyperparameters'],
    'experiment': ['run_experiments'],
    'analyze': ['analyze_results'],
    'plot': ['plot_results'],
    'advanced': ['advanced_analysis', 'plot_advanced_results', 'plot_publication_results'],
    'generalization': ['evaluate_generalization'],
    'generalization-analysis': ['analyze_generalization', 'plot_generalization', 'plot_generalization_refined'],
    'policy': ['analyze_policy', 'plot_policy_refined'],
}

def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return n

def seed(value):
    n = int(value)
    if not 0 <= n < 2**32:
        raise argparse.ArgumentTypeError('must be between 0 and 2**32-1')
    return n

def run_module(module, args=()):
    subprocess.run([sys.executable, '-m', 'experiments.' + module, *args], cwd=ROOT, check=True)

def demo(args):
    from config import TRAFFIC_CONFIGS
    from environments.runway_env import RunwayEnv, Action
    from experiments.evaluate import load_agent
    env = RunwayEnv(config=TRAFFIC_CONFIGS[args.traffic])
    agent = load_agent(args.agent, args.traffic, args.training_seed)
    obs, info = env.reset(seed=args.seed)
    print(f'{args.agent} | {args.traffic} | seed={args.seed}')
    try:
        for _ in range(args.steps):
            action = agent.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step {info['step']:3d} | {Action(action).name:7s} | landing={info['landing_queue_size']:3d} | takeoff={info['takeoff_queue_size']:3d} | reward={reward:7.2f}")
            if terminated or truncated:
                break
        print('\nSummary:')
        for key in ('completed_operations', 'remaining_aircraft', 'total_reward', 'total_queue_delay', 'total_urgent_delay', 'invalid_actions', 'throughput'):
            print(f'{key}: {info[key]}')
    finally:
        env.close()

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog='Research commands regenerate their respective outputs. Demo does not write files. Train writes only to results/exploratory/.')
    sub = parser.add_subparsers(dest='command', required=True)
    d = sub.add_parser('demo', help='Run a read-only scheduling demonstration')
    d.add_argument('--agent', choices=AGENTS, default='fcfs')
    d.add_argument('--traffic', choices=TRAFFIC, default='medium')
    d.add_argument('--steps', type=positive, default=30)
    d.add_argument('--seed', type=seed, default=90000)
    d.add_argument('--training-seed', type=seed, default=42)
    t = sub.add_parser('train', help='Train an exploratory model without replacing final models')
    t.add_argument('--agent', choices=AGENTS[2:], default='q_learning')
    t.add_argument('--traffic', choices=TRAFFIC, default='medium')
    t.add_argument('--episodes', type=positive, default=10)
    t.add_argument('--seed', type=seed, default=90000)
    sub.add_parser('test', help='Run the project test suite')
    # Forward existing module CLI options unchanged for single-module commands.
    for command, modules in MODULES.items():
        sub.add_parser(command, help='Run ' + ', '.join(modules), add_help=False if len(modules)==1 else True)
    argv = list(sys.argv[1:] if argv is None else argv)
    os.chdir(ROOT)
    try:
        if argv and argv[0] in MODULES and len(MODULES[argv[0]]) == 1:
            run_module(MODULES[argv[0]][0], argv[1:])
            return 0
        args = parser.parse_args(argv)
        if args.command == 'demo':
            if args.steps > 200:
                parser.error('--steps cannot exceed 200')
            demo(args)
        elif args.command == 'train':
            from experiments.train import train_agent
            train_agent(agent_type=args.agent, traffic=args.traffic, episodes=args.episodes, seed=args.seed, model_dir='results/exploratory/models', history_dir='results/exploratory/training')
        elif args.command == 'test':
            subprocess.run([sys.executable, '-m', 'pytest', 'tests/', '-q'], check=True)
        else:
            for module in MODULES[args.command]:
                run_module(module)
        return 0
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130

if __name__ == '__main__':
    sys.exit(main())
