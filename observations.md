Results and observations, if requested, go here
# Experimental Findings — Iteration 1

## Experimental Setup

The first experiment evaluated a tabular Q-Learning agent in a 5×5 grid-world environment. The agent started at position (0, 0) and was required to reach the goal at (4, 4). Three obstacle positions were included: (1, 1), (1, 2), and (3, 2).

The experiment tested 18 parameter combinations consisting of:

- **Exploration strategies:** constant epsilon and decaying epsilon.
- **Learning rates (α):** 0.1, 0.3, and 0.5.
- **Discount factors (γ):** 0.7, 0.9, and 0.99.

Each configuration was executed using five different random seeds, resulting in 90 total training runs. Each run trained for up to 5,000 episodes, with a maximum of 100 steps per episode.

The experiment recorded final success rate, average reward, average path length, convergence episode, and average training reward over consecutive windows of 100 episodes.

## Results and Observations

### Final Evaluation Results

The final evaluation metrics were identical across all 90 runs:

| Metric | Result |
|---|---:|
| Convergence episode | 300 |
| Success rate | 100% |
| Average reward | 93.00 |
| Average path length | 8.00 steps |

These results indicate that every tested configuration eventually learned a successful policy for the selected environment. The average path length of eight steps corresponds to the shortest route from the starting position to the goal.

The convergence episode was also identical across all runs. Since convergence was checked every 100 training episodes and required three consecutive successful evaluation windows, episode 300 was the first checkpoint at which convergence could be recorded.

### Training Reward and Exploration Strategy

Although final evaluation results were identical, the training reward data showed a clear difference between the two exploration strategies.

The following values represent average training reward across all 45 runs for each exploration strategy:

| Training episodes | Constant epsilon | Decaying epsilon |
|---|---:|---:|
| 1–100 | 86.35 | 9.65 |
| 101–200 | 90.73 | 76.18 |
| 201–300 | 90.81 | 85.34 |
| 401–500 | 90.98 | 90.68 |
| 901–1,000 | 90.91 | 92.73 |
| 1,901–2,000 | 90.87 | 92.80 |
| 2,901–3,000 | 90.86 | 92.85 |
| 3,901–4,000 | 90.88 | 92.83 |
| 4,901–5,000 | 90.81 | 92.81 |
[Download Data](build/Experiment_1_q_learning_diagnostics.csv)

The constant-epsilon strategy began with a higher average training reward because its exploration rate was set to 0.1. This meant the agent generally exploited its current knowledge while still taking random actions occasionally.

The decaying-epsilon strategy began with an exploration rate of 1.0. Consequently, the agent initially selected random actions much more frequently, resulting in a substantially lower average training reward during the first 100 episodes. As epsilon decreased, the agent increasingly relied on its learned policy, and its average training reward improved.

By the later training windows, the decaying-epsilon strategy achieved an average training reward of approximately 92.8, compared with approximately 90.8 for constant epsilon.

This difference is consistent with the exploration schedules: constant epsilon continued to select random actions throughout training, while decaying epsilon eventually reduced random exploration to its minimum value.

### Interpretation

The results demonstrate that exploration strategy influenced the agent's training behavior. However, the final evaluation metrics did not distinguish between the tested configurations because all agents learned the shortest successful route in this relatively small environment.

The identical final results do not necessarily mean that learning rate and discount factor had no effect. Rather, the environment may not have been sufficiently challenging for differences in these parameters to produce measurable differences in final performance.

The initial experiment therefore provides evidence that exploration strategy affects training reward over time, while also revealing a limitation in the experimental environment and evaluation metrics: the task was simple enough that every configuration achieved the same final outcome.

## Limitations

Several limitations should be considered when interpreting these results:

1. **Environment difficulty:** The 5×5 grid-world provided a relatively straightforward navigation task. All tested configurations were able to learn the optimal route.
2. **Identical final metrics:** Because every configuration achieved a 100% success rate and an eight-step path, final evaluation metrics were not useful for distinguishing performance between configurations.
3. **Exploration initialization:** Constant epsilon began at 0.1, while decaying epsilon began at 1.0. This makes it difficult to isolate the effect of the exploration schedule from the effect of the initial exploration rate.
4. **Convergence measurement resolution:** Convergence was checked only once every 100 episodes. As a result, the recorded convergence episode provides limited precision about when an agent actually learned a successful policy.
5. **Limited random seeds:** Five seeds were used per configuration. Additional runs could provide more reliable estimates of performance variability.

## Planned Improvements

A second experiment should address these limitations while preserving the ability to compare results with the original experiment.

The next iteration will use the same learning rates and discount factors but will begin both exploration strategies at epsilon = 0.1. Constant epsilon will remain at 0.1, while decaying epsilon will gradually decrease toward 0.01. This will make the exploration schedule a more controlled variable.

The environment should also be made more challenging by increasing the grid size and introducing additional obstacles, dead ends, or alternative routes. This should provide a better opportunity to observe differences in learning behavior and final performance.

Finally, convergence should be checked more frequently, and the experiment should record evaluation results at each checkpoint. This will provide a more detailed view of how quickly each configuration learns a reliable policy.

## Conclusion

The first experiment successfully demonstrated that different exploration strategies can produce noticeably different training-reward patterns. Decaying epsilon initially performed poorly because of its high exploration rate, but eventually achieved higher average training rewards as exploration decreased. Despite these differences, every configuration learned the shortest successful route and achieved identical final evaluation metrics.

These findings suggest that a more challenging environment and a more controlled comparison of exploration schedules are necessary to better evaluate how exploration strategy, learning rate, and discount factor influence Q-Learning performance.

# Experimental Findings — Iteration 2

## Experimental Setup

The second experiment was designed to address limitations identified during the first experiment. In particular, the exploration strategies were adjusted to begin with the same initial exploration rate, the environment was expanded, convergence was measured more frequently, and the number of random seeds was increased.

Two grid-world environments were tested:

- **Environment A — 5×5 baseline:** The original environment, with a starting position of (0, 0), a goal at (4, 4), and three obstacles.
- **Environment B — 8×8 challenging:** A larger environment with alternating horizontal obstacle walls and openings. The starting position was (0, 0), and the goal was at (7, 7).

The experiment evaluated the following parameter combinations:

- **Exploration strategies:** Constant epsilon and decaying epsilon.
- **Learning rates (α):** 0.1, 0.3, and 0.5.
- **Discount factors (γ):** 0.7, 0.9, and 0.99.

Both exploration strategies began with an initial epsilon of 0.1. Constant epsilon remained at 0.1 throughout training, while decaying epsilon decreased toward a minimum of 0.01 using a decay rate of 0.999.

Each configuration was executed using ten random seeds, resulting in 360 total training runs across both environments. Each run trained for 5,000 episodes, with a maximum of 100 steps per episode.

Convergence was evaluated every 50 episodes. An agent was considered converged after achieving at least a 95% success rate across three consecutive evaluation windows, each containing 100 evaluation episodes.

The experiment recorded convergence episode, final success rate, average evaluation reward, average path length, and average training reward over windows of 100 training episodes.

## Results and Observations

### Final Evaluation Results

All 360 training runs successfully converged and achieved a 100% final evaluation success rate.

| Metric | 5×5 Baseline | 8×8 Challenging |
|---|---:|---:|
| Number of runs | 180 | 180 |
| Average convergence episode | 150.83 | 205.28 |
| Minimum convergence episode | 150 | 150 |
| Maximum convergence episode | 200 | 350 |
| Success rate | 100% | 100% |
| Average reward | 93.00 | 73.00 |
| Average path length | 8 steps | 28 steps |

The larger environment required more training on average. Its mean convergence episode was approximately 205, compared with approximately 151 for the original environment.

The optimal path also increased from eight steps in the 5×5 environment to 28 steps in the 8×8 environment. This resulted in a lower final average reward in the larger environment.

Although the final success rates remained identical, the more challenging environment produced greater variation in convergence time. This made it more useful for evaluating differences between learning configurations.

### Learning Rate and Convergence

One of the most noticeable findings came from comparing learning rates in the 8×8 environment.

The average convergence episodes across both exploration strategies were:

| Learning rate (α) | Average convergence episode |
|---|---:|
| 0.1 | 275.0 |
| 0.3 | 190.8 |
| 0.5 | 150.0 |

The learning rate of 0.5 produced the fastest convergence, with all runs reaching the convergence criterion at episode 150. The learning rate of 0.3 required approximately 191 episodes on average, while the learning rate of 0.1 required approximately 275 episodes.

These results suggest that the learning rate had a meaningful influence on how quickly the agent learned a successful policy in the more challenging environment.

The difference was much less noticeable in the original 5×5 environment. This supports the observation that the larger environment provided a better opportunity to distinguish between learning configurations.

### Exploration Strategy and Training Reward

Both exploration strategies began with the same initial epsilon of 0.1, making this comparison more controlled than the first experiment.

The average training rewards for the first and final 100-episode windows were:

| Environment | Strategy | Episodes 1–100 | Episodes 4901–5000 |
|---|---|---:|---:|
| 5×5 Baseline | Constant | 86.67 | 90.82 |
| 5×5 Baseline | Decaying | 86.78 | 92.82 |
| 8×8 Challenging | Constant | 13.11 | 63.80 |
| 8×8 Challenging | Decaying | 13.56 | 72.16 |

The decaying-epsilon strategy achieved higher average training rewards in the later stages of training for both environments.

In the 8×8 environment, decaying epsilon achieved a final-window average training reward of approximately 72.16, compared with 63.80 for constant epsilon. This represents a difference of approximately 8.36 reward points.

This behavior is consistent with the exploration schedules. Constant epsilon continued to select random actions 10% of the time throughout training, while decaying epsilon gradually reduced random exploration toward 1%.

As a result, the decaying-epsilon agent increasingly relied on its learned policy and accumulated higher rewards during later training episodes.

The early training rewards in the 8×8 environment were considerably lower than those in the 5×5 environment. This reflects the additional difficulty of navigating the larger grid and learning its longer route.

### Discount Factor and Convergence

The discount factor had a comparatively small effect on convergence time in the 8×8 environment.

| Discount factor (γ) | Average convergence episode |
|---|---:|
| 0.70 | 208.3 |
| 0.90 | 204.2 |
| 0.99 | 203.3 |

The differences between these values were relatively small compared with the differences observed between learning rates.

For the environments and parameter ranges tested, the results suggest that learning rate had a stronger relationship with convergence time than discount factor.

This does not establish that the discount factor is unimportant in Q-Learning. Its influence may become more apparent in environments with different reward structures, longer-term decisions, or more complex navigation choices.

### Comparison of Exploration Strategies and Convergence

Although decaying epsilon produced higher late-training rewards, it did not produce noticeably faster convergence in the 8×8 environment.

The average convergence episodes were:

| Strategy | Average convergence episode |
|---|---:|
| Constant epsilon | 203.89 |
| Decaying epsilon | 206.67 |

The difference was small compared with the variation between learning rates.

This is an important distinction: a strategy can accumulate higher rewards during training without necessarily reaching the convergence criterion sooner. In this experiment, decaying epsilon improved late-training reward, but both strategies eventually learned successful policies.

## Interpretation

Iteration 2 provided more informative results than the initial experiment.

The larger 8×8 environment increased the average convergence time and revealed a noticeable relationship between learning rate and convergence. In particular, the learning rate of 0.5 converged substantially faster than 0.1 in the challenging environment.

The exploration comparison also produced a consistent result. Decaying epsilon achieved higher late-training rewards than constant epsilon in both environments. This suggests that gradually reducing exploration helped the agent rely more heavily on its learned policy during later training.

However, all configurations still achieved a 100% final success rate and the shortest available path in their respective environments. Therefore, final evaluation performance alone was not sufficient to distinguish between the configurations.

The training reward and convergence measurements were more useful for identifying differences in learning behavior.

## Limitations

Several limitations remain in the second experiment:

1. **Final performance saturation:** Every configuration eventually achieved a 100% success rate and the optimal path length. A more difficult environment may be necessary to distinguish final policy quality.
2. **Limited environment variety:** Only two grid-world environments were tested. Additional obstacle layouts and reward structures could provide a more comprehensive comparison.
3. **Discount factor differences:** The tested discount factors produced relatively similar convergence times. More complex environments may be needed to observe stronger differences.
4. **Random seed count:** Ten seeds provide more observations than the first experiment, but additional seeds could improve confidence in the reported averages and variability.
5. **Convergence measurement:** Evaluations were performed every 50 episodes. This provides better resolution than the first experiment, but convergence is still recorded at discrete checkpoints.
6. **Evaluation and training randomness:** Random tie-breaking during greedy evaluation should be isolated from the training random-number generator to improve experimental reproducibility, if it is still using the same generator.

## Conclusion

The second experiment demonstrated that environment difficulty can influence the ability to distinguish between Q-Learning configurations.

The 8×8 environment revealed a substantial relationship between learning rate and convergence time. The learning rate of 0.5 converged fastest, followed by 0.3 and 0.1.

Decaying epsilon consistently produced higher late-training rewards than constant epsilon, indicating that reducing exploration over time helped the agent rely more effectively on its learned policy.

The discount factor had a smaller observed effect on convergence time across the tested environments.

Although all configurations eventually achieved optimal navigation performance, the differences in training reward and convergence time provide meaningful evidence about how exploration strategies and learning parameters influence the learning process.

These findings support the use of more challenging environments and additional evaluation metrics when studying the behavior of Q-Learning agents.