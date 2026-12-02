#include "alg_q_learning.h"
#include "alg_grid_world.h"
#include <iostream>
#include <vector>
#include <iomanip>
#include <fstream>
#include <algorithm>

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

    vector<unsigned int> seeds = {
        42, 123, 456, 789, 1000
    };

    // Create a CSV file to record individual experiment results.
    ofstream diagnostics("Experiment_1_q_learning_diagnostics.csv");

    if (!diagnostics.is_open())
    {
        cerr << "Error: Could not create diagnostics CSV file.\n";
        return 1;
    }

    diagnostics << fixed << setprecision(6);

    diagnostics
        << "Strategy,Alpha,Gamma,Seed,ConvergenceEpisode,"
        << "SuccessRate,AverageReward,AveragePathLength";

    for (int start = 1; start <= episodes; start += 100)
    {
        int end = min(start + 99, episodes);

        diagnostics << ",TrainingReward_"
                    << start << "_" << end;
    }

    diagnostics << '\n';

    // Calculate average training reward over a specified episode range.
    // Episode numbers are 1-based.
    auto averageTrainingReward =
        [](const vector<double>& rewards, int firstEpisode, int lastEpisode)
    {
        int begin = firstEpisode - 1;
        int end = min(lastEpisode, static_cast<int>(rewards.size()));

        if (begin >= end)
        {
            return 0.0;
        }

        double total = 0.0;

        for (int i = begin; i < end; i++)
        {
            total += rewards[i];
        }

        return total / (end - begin);
    };

    // 4. Run experiments using different configurations
    cout << "Q-Learning Grid Navigation Experiments\n";
    cout << "Environment: " << environment.getRows() << " x " << environment.getCols() << '\n';
    cout << "Training episodes: " << episodes << "\n\n";

    cout << left
        << setw(18) << "Exploration"
        << setw(12) << "Alpha"
        << setw(12) << "Gamma"
        << setw(18) << "Avg Convergence"
        << setw(15) << "Success Rate"
        << setw(18) << "Avg Reward"
        << setw(18) << "Avg Path Length"
        << setw(15) << "Converged"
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

                double totalConvergence = 0.0;
                double totalSuccessRate = 0.0;
                double totalReward = 0.0;
                double totalPathLength = 0.0;

                int convergedRuns = 0;

                string strategyName =
                    (strategy == ExplorationStrategy::ConstantEpsilon)
                    ? "Constant"
                    : "Decaying";

                for (unsigned int seed : seeds)
                {
                    ExperimentResult result = runExperiment(environment, config, seed);

                    // Record detailed results for this individual run.
                    diagnostics
                        << strategyName << ","
                        << alpha << ","
                        << gamma << ","
                        << seed << ","
                        << result.convergenceEpisode << ","
                        << result.successRate << ","
                        << result.averageReward << ","
                        << result.averagePathLength;

                    // Record average training reward for every 100-episode window.
                    for (int start = 1; start <= episodes; start += 100)
                    {
                        int end = min(start + 99, episodes);

                        double windowAverage = averageTrainingReward(
                            result.trainingRewards,
                            start,
                            end
                        );

                        diagnostics << "," << windowAverage;
                    }

                    diagnostics << '\n';

                    // Only average convergence episodes from successful runs.
                    if (result.convergenceEpisode != -1)
                    {
                        totalConvergence += result.convergenceEpisode;
                        convergedRuns++;
                    }

                    totalSuccessRate += result.successRate;
                    totalReward += result.averageReward;
                    totalPathLength += result.averagePathLength;
                }

                // Calculate averages across all runs.
                double averageConvergence =
                    (convergedRuns > 0)
                    ? totalConvergence / convergedRuns
                    : -1.0;

                double averageSuccessRate = totalSuccessRate / seeds.size();
                double averageReward = totalReward / seeds.size();
                double averagePathLength = totalPathLength / seeds.size();

                // // Print the averaged results.
                // string strategyName =
                //     (strategy == ExplorationStrategy::ConstantEpsilon)
                //     ? "Constant"
                //     : "Decaying";

                cout << left
                    << setw(18) << strategyName
                    << setw(12) << alpha
                    << setw(12) << gamma
                    << setw(18) << averageConvergence
                    << setw(15) << fixed << setprecision(2)
                    << averageSuccessRate
                    << setw(18) << averageReward
                    << setw(18) << averagePathLength
                    << setw(15) << (to_string(convergedRuns) + "/5")
                    << '\n';
            }
        }
    }

    diagnostics.close();

    cout << "\nExperiments completed.\n";
    cout << "Detailed results saved to Experiment_1_q_learning_diagnostics.csv\n";

    return 0;
}

