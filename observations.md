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