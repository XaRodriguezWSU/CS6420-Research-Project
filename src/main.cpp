#include "alg_q_learning.h"
#include "alg_grid_world.h"
#include <iostream>
#include <vector>
#include <iomanip>

using namespace std;

int main()
{
    // 1. Configure environment
    std::vector<Position> obstacles = {
        {1, 1},
        {1, 2},
        {3, 2}
    };

    GridWorld environment(
        5,                  // rows
        5,                  // cols
        {0, 0},             // start
        {4, 4},             // goal
        obstacles
    );

    // 2. Define the parameter values for experiments
    vector<double> learningRates = {0.1, 0.3, 0.5};
    vector<double> discountFactors = {0.7, 0.9, 0.99};

    vector<ExplorationStrategy> strategies = {
        ExplorationStrategy::ConstantEpsilon,
        ExplorationStrategy::DecayingEpsilon
    };

    // 3. Set general training parameters
    const int episodes = 5000;
    const int maxStepsPerEpisode = 100;

    // 4. Run experiments using different configurations
    cout << "Q-Learning Grid Navigation Experiments\n";
    cout << "Environment: " << environment.getRows() << " x " << environment.getCols() << '\n';
    cout << "Training episodes: " << episodes << "\n\n";

    cout << left
         << setw(18) << "Exploration"
         << setw(12) << "Alpha"
         << setw(12) << "Gamma"
         << setw(18) << "Convergence"
         << setw(15) << "Success Rate"
         << setw(18) << "Avg Reward"
         << setw(18) << "Avg Path Length"
         << '\n';

    cout << string(111, '-') << '\n';

    for (ExplorationStrategy strategy : strategies)
    {
        for (double alpha : learningRates)
        {
            for (double gamma : discountFactors)
            {
                // Create a configuration for this experiment
                QLearningConfig config;

                config.learningRate = alpha;
                config.discountFactor = gamma;
                config.explorationStrategy = strategy;

                if (strategy == ExplorationStrategy::ConstantEpsilon)
                {
                    config.initialEpsilon = 0.1;
                }
                else
                {
                    config.initialEpsilon = 1.0;
                }

                config.minimumEpsilon = 0.01;
                config.epsilonDecay = 0.995;

                config.episodes = episodes;
                config.maxStepsPerEpisode = maxStepsPerEpisode;

                // Run the Q-Learning experiment
                ExperimentResult result =
                    runExperiment(environment, config);

                // Print the results
                string strategyName =
                    (strategy == ExplorationStrategy::ConstantEpsilon)
                    ? "Constant"
                    : "Decaying";

                cout << left
                     << setw(18) << strategyName
                     << setw(12) << alpha
                     << setw(12) << gamma
                     << setw(18) << result.convergenceEpisode
                     << setw(15) << fixed << setprecision(2)
                     << result.successRate
                     << setw(18) << result.averageReward
                     << setw(18) << result.averagePathLength
                     << '\n';
            }
        }
    }

    cout << "\nExperiments completed.\n";

    return 0;
}

