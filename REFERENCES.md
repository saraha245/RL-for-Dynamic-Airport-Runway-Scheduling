# References and Code Attribution

## Academic References

The following publications provide the theoretical foundations, domain-specific motivation, and methodological background for this project.

### Airport Runway Scheduling and Air Traffic Management

[1] Bennell, J. A., Mesgarpour, M., and Potts, C. N. (2011). Airport runway scheduling. *4OR*, 9, 115–138.
[https://doi.org/10.1007/s10288-011-0172-x](https://doi.org/10.1007/s10288-011-0172-x)

[2] Liu, H., Li, S., Sun, F., Fan, W., Ip, W\.-H., and Yung, K.-L. (2024). Adaptive dynamic programming with reinforcement learning on optimization of flight departure scheduling. *Aerospace*, 11(9), 754.
[https://doi.org/10.3390/aerospace11090754](https://doi.org/10.3390/aerospace11090754)

[3] Memarzadeh, M., and Kalyanam, K. (2024). Runway configuration assistance: An offline reinforcement learning method for air traffic management. *Journal of Aerospace Information Systems*. Published online December 4, 2024.
[https://doi.org/10.2514/1.I011470](https://doi.org/10.2514/1.I011470)

[4] Jacquillat, A., Odoni, A. R., and Webster, M. D. Dynamic control of runway configurations and of arrival and departure service rates at JFK Airport under stochastic queue conditions. *Transportation Science*, 51(1), 155–176.
[https://doi.org/10.1287/trsc.2015.0644](https://doi.org/10.1287/trsc.2015.0644)

[5] Itoh, E., and Mitici, M. (2019). Queue-based modeling of the aircraft arrival process at a single airport. *Aerospace*, 6(10), 103.
[https://doi.org/10.3390/aerospace6100103](https://doi.org/10.3390/aerospace6100103)

[8] Chandran, B., and Balakrishnan, H. (2007). A dynamic programming algorithm for robust runway scheduling. *Proceedings of the American Control Conference*.
[https://www.mit.edu/\~hamsa/pubs/ACC07.pdf](https://www.mit.edu/~hamsa/pubs/ACC07.pdf)

These publications motivated the use of stochastic aircraft arrivals, queue-based runway modeling, scheduling baselines, urgency-sensitive objectives, and evaluation under varying traffic conditions. Their airport-specific optimization algorithms were not directly implemented in this project.

### Reinforcement Learning Foundations

[6] Watkins, C. J. C. H., and Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.
[https://doi.org/10.1007/BF00992698](https://doi.org/10.1007/BF00992698)

[11] Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
[http://incompleteideas.net/book/the-book-2nd.html](http://incompleteideas.net/book/the-book-2nd.html)

[12] Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
[https://doi.org/10.1038/nature14236](https://doi.org/10.1038/nature14236)

These references provide the theoretical foundations for sequential decision-making, temporal-difference learning, epsilon-greedy exploration, tabular Q-learning, neural action-value approximation, experience replay, and target networks.

### Reinforcement Learning for Scheduling

[7] Yang, B., Chen, X., Zhang, C., and Xiong, J. (2024). Solving resource allocation and production scheduling problems in aerospace industry using double deep Q-network with state feature images. *Preprint*.
[https://doi.org/10.2139/ssrn.4706043](https://doi.org/10.2139/ssrn.4706043)

[9] Waschneck, B., Reichstaller, A., Belzner, L., Altenmüller, T., Bauernhansl, T., Knapp, A., and Kyek, A. (2018). Optimization of global production scheduling with deep reinforcement learning. *Procedia CIRP*, 72, 1264–1269.
[https://doi.org/10.1016/j.procir.2018.03.212](https://doi.org/10.1016/j.procir.2018.03.212)

These studies provide additional motivation for applying reinforcement learning to resource allocation and scheduling problems, particularly the representation of scheduling states and the design of reward functions. The present project implements standard DQN rather than Double DQN.

### Reinforcement Learning Environment Interfaces

[10] Towers, M., et al. (2025). Gymnasium: A standard interface for reinforcement learning environments. *Advances in Neural Information Processing Systems*, 38, Datasets and Benchmarks Track.
[https://doi.org/10.52202/085713-4916](https://doi.org/10.52202/085713-4916)

Gymnasium provides the standardized environment interface used by the custom runway simulator, including observation and action spaces, seeded initialization, state transitions, rewards, and episode termination and truncation.

## Course Materials and Algorithmic Attribution

CSCE 642: Deep Reinforcement Learning, Texas A&M University.

Course repository:
[https://github.com/Pi-Star-Lab/csce642-deepRL](https://github.com/Pi-Star-Lab/csce642-deepRL)

Course lectures and educational implementations were consulted to understand reinforcement learning algorithms, environment interaction, temporal-difference updates, epsilon-greedy exploration, experience replay, and target-network updates.

The project uses project-specific implementations of Q-learning and DQN designed for the runway scheduling environment. Course assignment solutions and the course repository's solver framework are not distributed as part of this repository.

## Software Dependencies

The project uses the following external software libraries:

| Library    | Purpose                                                                                         | Documentation                                                  |
| ---------- | ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| Gymnasium  | Environment interface, observation spaces, action spaces, and seeded environment initialization | [https://gymnasium.farama.org/](https://gymnasium.farama.org/) |
| NumPy      | Numerical computation, random sampling, state discretization, and array operations              | [https://numpy.org/](https://numpy.org/)                       |
| PyTorch    | Neural network implementation, automatic differentiation, optimization, and model serialization | [https://pytorch.org/](https://pytorch.org/)                   |
| pandas     | Experimental datasets, aggregation, and CSV processing                                          | [https://pandas.pydata.org/](https://pandas.pydata.org/)       |
| Matplotlib | Experimental figures and publication visualizations                                             | [https://matplotlib.org/](https://matplotlib.org/)             |
| SciPy      | Statistical inference, confidence intervals, and hypothesis testing                             | [https://scipy.org/](https://scipy.org/)                       |
| pytest     | Automated implementation and environment testing                                                | [https://docs.pytest.org/](https://docs.pytest.org/)           |

Exact versions of the software dependencies used in the experiments are recorded in `requirements-lock.txt`. Flexible installation requirements are provided in `requirements.txt`.

These libraries remain subject to their respective licenses.

## Implementation Attribution

| Project component                        | Implementation basis                                                          |
| ---------------------------------------- | ----------------------------------------------------------------------------- |
| `environments/runway_env.py`             | Custom runway scheduling simulation using the Gymnasium interface             |
| `agents/fcfs.py`                         | Project-specific implementation of first-come, first-served scheduling        |
| `agents/landing_priority.py`             | Project-specific landing-priority scheduling heuristic                        |
| `agents/q_learning.py`                   | Tabular Q-learning based on standard reinforcement learning theory            |
| `agents/dqn.py`                          | Standard DQN using PyTorch, experience replay, and a target network           |
| `config.py`                              | Project-specific environment, training, tuning, and evaluation configurations |
| `experiments/train.py`                   | Project-specific training pipeline                                            |
| `experiments/tune_hyperparameters.py`    | Project-specific hyperparameter sensitivity analysis                          |
| `experiments/evaluate.py`                | Project-specific scheduling evaluation and metric collection                  |
| `experiments/run_experiments.py`         | Controlled multi-seed experimental pipeline                                   |
| `experiments/analyze_results.py`         | Statistical aggregation and paired performance comparisons                    |
| `experiments/advanced_analysis.py`       | Optimality, reliability, reward decomposition, and service-equity analysis    |
| `experiments/evaluate_generalization.py` | Frozen-policy evaluation under alternative traffic distributions              |
| `experiments/analyze_generalization.py`  | Generalization, robustness, and state-coverage analysis                       |
| `experiments/analyze_policy.py`          | Observational scheduling policy analysis                                      |
| `experiments/plot_*.py`                  | Project-specific experimental and publication visualizations                  |
| `tests/`                                 | Automated environment, baseline, and reinforcement learning tests             |
| `main.py`                                | Unified command-line executable                                               |

The runway environment, scheduling policies, experimental configurations, evaluation procedures, and analysis pipeline were developed specifically for this course project using established algorithms and external software libraries.

## Experimental Data Attribution

Aircraft traffic is generated synthetically using seeded stochastic arrival processes implemented within the simulator.

The experimental results, trained model parameters, statistical tables, and figures were generated by executing the project implementation. No external operational airport traffic dataset was used.

The simulated urgency threshold and runway service assumptions are research abstractions and should not be interpreted as operational aviation safety standards.

## AI-Assisted Development

OpenAI ChatGPT was used to assist with project planning, implementation, debugging, testing, experimental analysis, and documentation.

The project authors are responsible for reviewing the implementation, interpreting the experimental results, and ensuring compliance with course requirements.

## Project Authors

Sarah Ahmed and Mahika Peri

Texas A&M University
CSCE 642 — Deep Reinforcement Learning
