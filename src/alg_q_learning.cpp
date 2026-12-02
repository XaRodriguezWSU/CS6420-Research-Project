#include <iostream>
#include <fstream>
#include "alg_graphs.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "alg_q_learning.h"

// Helper functions
namespace
{
    // Validate the configuration before training.
    void validateConfig(const QLearningConfig& config)
    {
        if (config.learningRate <= 0.0 || config.learningRate > 1.0)
        {
            throw std::invalid_argument("Learning rate must be greater than 0 and at most 1.");
        }

        if (config.discountFactor < 0.0 || config.discountFactor > 1.0)
        {
            throw std::invalid_argument("Discount factor must be between 0 and 1.");
        }

        if (config.initialEpsilon < 0.0 ||
            config.initialEpsilon > 1.0 ||
            config.minimumEpsilon < 0.0 ||
            config.minimumEpsilon > 1.0 ||
            config.minimumEpsilon > config.initialEpsilon)
        {
            throw std::invalid_argument("Invalid epsilon values.");
        }

        if (config.epsilonDecay <= 0.0 || config.epsilonDecay > 1.0)
        {
            throw std::invalid_argument("Epsilon decay must be greater than 0 and at most 1.");
        }

        if (config.episodes <= 0 ||
            config.maxStepsPerEpisode <= 0 ||
            config.evaluationEpisodes <= 0 ||
            config.evaluationInterval <= 0 ||
            config.convergenceWindows <= 0)
        {
            throw std::invalid_argument("Episode and step counts must be positive.");
        }

        if (config.convergenceThreshold < 0.0 ||config.convergenceThreshold > 1.0)
        {
            throw std::invalid_argument("Convergence threshold must be between 0 and 1.");
        }
    }

    // Stores the measurements from an evaluation run.
    struct EvaluationStats
    {
        double successRate = 0.0;
        double averageReward = 0.0;
        double averagePathLength = 0.0;
    };

    // Evaluate the learned policy without updating the Q-table.
    EvaluationStats evaluateAgent(
        QLearningAgent& agent,
        const GridWorld& environment,
        const QLearningConfig& config
    )
    {
        int successfulEpisodes = 0;

        double totalReward = 0.0;
        double totalSuccessfulPathLength = 0.0;

        for (int episode = 0; episode < config.evaluationEpisodes; episode++)
        {
            Position state = environment.getStart();

            double episodeReward = 0.0;
            int steps = 0;

            bool reachedGoal = false;

            while (steps < config.maxStepsPerEpisode)
            {
                int stateIndex = environment.toIndex(state);

                // Evaluation uses the best-known action.
                Action action = agent.getBestAction(stateIndex);

                StepResult result = environment.step(state, action);

                episodeReward += result.reward;
                steps++;

                state = result.nextState;

                if (result.reachedGoal)
                {
                    reachedGoal = true;
                    break;
                }
            }

            totalReward += episodeReward;

            if (reachedGoal)
            {
                successfulEpisodes++;
                totalSuccessfulPathLength += steps;
            }
        }

        EvaluationStats stats;

        stats.successRate = static_cast<double>(successfulEpisodes) / config.evaluationEpisodes;

        stats.averageReward = totalReward / config.evaluationEpisodes;

        if (successfulEpisodes > 0)
        {
            stats.averagePathLength = totalSuccessfulPathLength / successfulEpisodes;
        }

        return stats;
    }
}

// Q-Learning agent constructor
QLearningAgent::QLearningAgent(
    int stateCount,
    unsigned int randomSeed
)
    : stateCount(stateCount),
      actionCount(4),
      qTable(stateCount, std::vector<double>(4, 0.0)),
      randomGenerator(randomSeed)
{
    if (stateCount <= 0)
    {
        throw std::invalid_argument("State count must be positive." );
    }
}

// Random action selection
Action QLearningAgent::getRandomAction()
{
    std::uniform_int_distribution<int> distribution(0, actionCount - 1);

    int actionIndex = distribution(randomGenerator);

    return GridWorld::getActions()[actionIndex];
}

// Epsilon-greedy action selection
Action QLearningAgent::chooseAction(
    int state,
    double epsilon
)
{
    if (state < 0 || state >= stateCount)
    {
        throw std::out_of_range("State index is outside the Q-table.");
    }

    if (epsilon < 0.0 || epsilon > 1.0)
    {
        throw std::invalid_argument("Epsilon must be between 0 and 1.");
    }

    std::uniform_real_distribution<double> distribution(0.0, 1.0);

    // Explore with probability epsilon.
    if (distribution(randomGenerator) < epsilon)
    {
        return getRandomAction();
    }

    // Otherwise, exploit the best-known action.
    return getBestAction(state);
}

// Q-value update
void QLearningAgent::updateQValue(
    int state,
    Action action,
    double reward,
    int nextState,
    bool terminal,
    double learningRate,
    double discountFactor
)
{
    if (state < 0 || state >= stateCount ||
        nextState < 0 || nextState >= stateCount)
    {
        throw std::out_of_range("State index is outside the Q-table.");
    }

    if (learningRate <= 0.0 || learningRate > 1.0)
    {
        throw std::invalid_argument("Learning rate must be greater than 0 and at most 1.");
    }

    if (discountFactor < 0.0 || discountFactor > 1.0)
    {
        throw std::invalid_argument("Discount factor must be between 0 and 1.");
    }

    int actionIndex = static_cast<int>(action);

    if (actionIndex < 0 || actionIndex >= actionCount)
    {
        throw std::invalid_argument("Invalid action.");
    }

    // Current Q-value.
    double currentQ = qTable[state][actionIndex];

    // Future reward is zero when the next state is terminal.
    double bestFutureQ = 0.0;

    if (!terminal)
    {
        bestFutureQ = *std::max_element(qTable[nextState].begin(), qTable[nextState].end());
    }

    // Q-Learning update equation.
    double target = reward + discountFactor * bestFutureQ;

    qTable[state][actionIndex] = currentQ + learningRate * (target - currentQ);
}

// Retrieve a Q-value
double QLearningAgent::getQValue(
    int state,
    Action action
) const
{
    if (state < 0 || state >= stateCount)
    {
        throw std::out_of_range("State index is outside the Q-table.");
    }

    int actionIndex = static_cast<int>(action);

    if (actionIndex < 0 || actionIndex >= actionCount)
    {
        throw std::invalid_argument("Invalid action.");
    }

    return qTable[state][actionIndex];
}

// Retrieve the best-known action
Action QLearningAgent::getBestAction(int state)
{
    if (state < 0 || state >= stateCount)
    {
        throw std::out_of_range("State index is outside the Q-table.");
    }

    double highestValue = *std::max_element(qTable[state].begin(), qTable[state].end());

    // Collect all actions tied for the highest value.
    std::vector<Action> bestActions;

    for (const Action action : GridWorld::getActions())
    {
        if (getQValue(state, action) == highestValue)
        {
            bestActions.push_back(action);
        }
    }

    // Randomly break ties between equally valued actions.
    std::uniform_int_distribution<int> distribution(0, static_cast<int>(bestActions.size()) - 1);

    return bestActions[distribution(randomGenerator)];
}

// Access the Q-table
const std::vector<std::vector<double>>&
QLearningAgent::getQTable() const
{
    return qTable;
}

// Train the agent
std::vector<double> QLearningAgent::train(
    const GridWorld& environment,
    const QLearningConfig& config,
    int* convergenceEpisode
)
{
    validateConfig(config);

    if (environment.getStateCount() != stateCount)
    {
        throw std::invalid_argument("Q-table size does not match the environment.");
    }

    if (convergenceEpisode != nullptr)
    {
        *convergenceEpisode = -1;
    }

    std::vector<double> trainingRewards;

    trainingRewards.reserve(config.episodes);

    double epsilon = config.initialEpsilon;

    int consecutiveSuccessfulWindows = 0;

    // Run the training episodes.
    for (int episode = 1; episode <= config.episodes; episode++)
    {
        Position state = environment.getStart();

        double episodeReward = 0.0;

        // Run the current episode.
        for (int step = 0; step < config.maxStepsPerEpisode; step++)
        {
            int stateIndex = environment.toIndex(state);

            // Choose an action using epsilon-greedy exploration.
            Action action = chooseAction(stateIndex, epsilon);

            // Execute the action in the environment.
            StepResult result = environment.step(state, action);

            int nextStateIndex = environment.toIndex(result.nextState);

            // Update the Q-table.
            updateQValue(
                stateIndex,
                action,
                result.reward,
                nextStateIndex,
                result.reachedGoal,
                config.learningRate,
                config.discountFactor
            );

            episodeReward += result.reward;

            state = result.nextState;

            // End the episode if the goal is reached.
            if (result.reachedGoal)
            {
                break;
            }
        }

        trainingRewards.push_back(episodeReward);

        // Decay epsilon after each training episode.
        if (config.explorationStrategy == ExplorationStrategy::DecayingEpsilon)
        {
            epsilon = std::max(config.minimumEpsilon, epsilon * config.epsilonDecay);
        }

        // Evaluate the policy at regular intervals.
        if (episode % config.evaluationInterval == 0)
        {
            EvaluationStats evaluation = evaluateAgent(*this, environment, config);

            if (evaluation.successRate >= config.convergenceThreshold)
            {
                consecutiveSuccessfulWindows++;
            }
            else
            {
                consecutiveSuccessfulWindows = 0;
            }

            // Require multiple consecutive successful evaluations.
            if (consecutiveSuccessfulWindows >= config.convergenceWindows)
            {
                if (convergenceEpisode != nullptr && *convergenceEpisode == -1)
                {
                    *convergenceEpisode = episode;
                }
            }
        }
    }

    return trainingRewards;
}

// Run a complete experiment
ExperimentResult runExperiment(
    const GridWorld& environment,
    const QLearningConfig& config,
    unsigned int randomSeed
)
{
    validateConfig(config);

    // Create a new agent for this experiment.
    QLearningAgent agent(environment.getStateCount(), randomSeed);

    ExperimentResult result;

    // Train the agent and record its convergence episode.
    result.trainingRewards = agent.train(environment, config, &result.convergenceEpisode);

    // Evaluate the trained agent.
    EvaluationStats evaluation = evaluateAgent(agent, environment, config);

    // Store the final evaluation measurements.
    result.successRate = evaluation.successRate;
    result.averageReward = evaluation.averageReward;
    result.averagePathLength = evaluation.averagePathLength;

    return result;
}
