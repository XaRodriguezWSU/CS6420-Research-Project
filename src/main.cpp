#include "alg_q_learning.h"
#include <iostream>
#include <vector>
#include <iomanip>

using namespace std;

int main()
{
    GridWorld environment;

    environment.rows = 5;
    environment.cols = 5;

    environment.start = {0, 0};
    environment.goal = {4, 4};

    environment.obstacles = {
        {1, 1},
        {1, 2},
        {3, 2}
    };

    // --------------------------------------------------
    // 2. Define the parameter values for our experiments
    // --------------------------------------------------

    vector<double> learningRates = {0.1, 0.3, 0.5};
    vector<double> discountFactors = {0.7, 0.9, 0.99};

    vector<ExplorationStrategy> strategies = {
        ExplorationStrategy::ConstantEpsilon,
        ExplorationStrategy::DecayingEpsilon
    };

    // --------------------------------------------------
    // 3. Set general training parameters
    // --------------------------------------------------

    const int episodes = 5000;
    const int maxStepsPerEpisode = 100;

    const double initialEpsilon = 1.0;
    const double minimumEpsilon = 0.01;
    const double epsilonDecay = 0.995;

    // --------------------------------------------------
    // 4. Run experiments using different configurations
    // --------------------------------------------------

    cout << "Q-Learning Grid Navigation Experiments\n";
    cout << "========================================\n\n";

    cout << "Environment: " << environment.rows
         << " x " << environment.cols << '\n';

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

                config.initialEpsilon = initialEpsilon;
                config.minimumEpsilon = minimumEpsilon;
                config.epsilonDecay = epsilonDecay;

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

