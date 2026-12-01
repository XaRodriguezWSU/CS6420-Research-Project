#ifndef ALG_Q_LEARNING_H
#define ALG_Q_LEARNING_H

#include "alg_grid_world.h"

#include <vector>
#include <random>

// Exploration strategies
enum class ExplorationStrategy
{
    ConstantEpsilon,
    DecayingEpsilon
};

// Q-Learning configuration
struct QLearningConfig
{
    double learningRate = 0.1;
    double discountFactor = 0.9;

    ExplorationStrategy explorationStrategy = ExplorationStrategy::ConstantEpsilon;

    double initialEpsilon = 1.0;
    double minimumEpsilon = 0.01;
    double epsilonDecay = 0.995;

    int episodes = 5000;
    int maxStepsPerEpisode = 100;

    // Number of consecutive successful evaluation windows required to declare convergence.
    int convergenceWindows = 3;

    // Evaluation settings
    int evaluationEpisodes = 100;
    int evaluationInterval = 100;
    double convergenceThreshold = 0.95;
};

// Experiment results
struct ExperimentResult
{
    int convergenceEpisode = -1;

    double successRate = 0.0;
    double averageReward = 0.0;
    double averagePathLength = 0.0;

    std::vector<double> trainingRewards;
};


// Q-Learning agent
class QLearningAgent
{
private:
    // Number of possible states and actions.
    int stateCount;
    int actionCount;

    // Q-table: one row per state, one column per action.
    std::vector<std::vector<double>> qTable;

    // Random number generator.
    std::mt19937 randomGenerator;

    // Select a random action.
    Action getRandomAction();

public:
    // Constructor
    QLearningAgent(
        int stateCount,
        unsigned int randomSeed = 42
    );

    // Select an action using epsilon-greedy exploration.
    Action chooseAction(
        int state,
        double epsilon
    );

    // Update the Q-table using the Q-Learning equation.
    void updateQValue(
        int state,
        Action action,
        double reward,
        int nextState,
        bool terminal,
        double learningRate,
        double discountFactor
    );

    // Retrieve the Q-value for a particular state/action.
    double getQValue(
        int state,
        Action action
    ) const;

    // Retrieve the best action for a state.
    Action getBestAction(int state);

    // Access the complete Q-table.
    const std::vector<std::vector<double>>& getQTable() const;

    // Train the agent in the supplied environment.
    std::vector<double> train(
        const GridWorld& environment,
        const QLearningConfig& config,
        int* convergenceEpisode = nullptr
    );
};

// Experiment execution
ExperimentResult runExperiment(
    const GridWorld& environment,
    const QLearningConfig& config,
    unsigned int randomSeed = 42
);

#endif