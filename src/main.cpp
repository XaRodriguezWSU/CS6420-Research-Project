#include "alg_q_learning.h"
#include "alg_grid_world.h"
#include <iostream>
#include <vector>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <string>
#include <utility>

using namespace std;

int main(int argc, char* argv[])
{
    // 1. Configure the environments
    // Environment A: Original 5x5 baseline
    vector<Position> obstacles5x5 = {
        {1, 1},
        {1, 2},
        {3, 2}
    };

    GridWorld environment5x5(
        5,
        5,
        {0, 0},
        {4, 4},
        obstacles5x5
    );

    // Environment B: More challenging 8x8 maze
    vector<Position> obstacles8x8;

    // First horizontal wall: opening at column 7
    for (int col = 0; col <= 6; col++)
        obstacles8x8.push_back({1, col});

    // Second horizontal wall: opening at column 0
    for (int col = 1; col <= 7; col++)
        obstacles8x8.push_back({3, col});

    // Third horizontal wall: opening at column 7
    for (int col = 0; col <= 6; col++)
        obstacles8x8.push_back({5, col});

    GridWorld environment8x8(
        8,
        8,
        {0, 0},
        {7, 7},
        obstacles8x8
    );

    // Keep both environments in one collection.
    vector<pair<string, GridWorld*>> environments = {
        {"5x5_baseline", &environment5x5},
        {"8x8_challenging", &environment8x8}
    };

    // 2. Experiment parameters
    vector<double> learningRates = {0.1, 0.3, 0.5};
    vector<double> discountFactors = {0.7, 0.9, 0.99};

    vector<ExplorationStrategy> strategies = {
        ExplorationStrategy::ConstantEpsilon,
        ExplorationStrategy::DecayingEpsilon
    };

    const int episodes = 5000;
    const int maxStepsPerEpisode = 100;

    // Convergence evaluation settings
    const int evaluationInterval = 50;
    const int evaluationEpisodes = 100;
    const int convergenceWindows = 3;
    const double convergenceThreshold = 0.95;

    // CSV training reward window size
    const int rewardWindowSize = 100;

    // Ten independent random seeds
    vector<unsigned int> seeds = {
        42, 123, 456, 789, 1000,
        2024, 3141, 5678, 6789, 9999
    };

    // 3. Configure the CSV output filename
    // The user can supply a filename when running the program.
    // Example: ./prog1 iteration2.csv
        string outputPath =
        (argc > 1) ? argv[1] : "iteration2.csv";

    if (outputPath.find('/') == string::npos)
    {
        outputPath = "data/" + outputPath;
    }

    if (outputPath.size() < 4 ||
        outputPath.substr(outputPath.size() - 4) != ".csv")
    {
        outputPath += ".csv";
    }

    ofstream csvFile(outputPath);

    if (!csvFile.is_open())
    {
        cerr << "Error: Could not open CSV output file: " << outputPath << '\n';
        return 1;
    }

    cout << "Writing experiment diagnostics to: " << outputPath << "\n\n";

    // 4. Create the CSV header
    csvFile
        << "Environment,"
        << "Strategy,"
        << "Alpha,"
        << "Gamma,"
        << "Seed,"
        << "ConvergenceEpisode,"
        << "SuccessRate,"
        << "AverageReward,"
        << "AveragePathLength";

    // Dynamically generate training reward columns.
    for (int start = 0; start < episodes; start += rewardWindowSize)
    {
        int end = min(start + rewardWindowSize, episodes);

        csvFile << ",TrainingReward_Episodes_" << start + 1 << "_" << end;
    }

    csvFile << '\n';
    csvFile << fixed << setprecision(6);

    // 5. Run experiments for each environment
    cout << "Q-Learning Grid Navigation Experiments\n";
    cout << "Training episodes: " << episodes << '\n';
    cout << "Random seeds per configuration: " << seeds.size() << '\n';
    cout << "Evaluation interval: " << evaluationInterval << '\n';
    cout << "Reward window size: " << rewardWindowSize << "\n\n";

    for (const auto& [environmentName, environmentPtr] : environments)
    {
        GridWorld& environment = *environmentPtr;

        cout << "\n====================================================\n";
        cout << "Environment: " << environmentName << '\n';
        cout << "Grid size: "
             << environment.getRows() << " x "
             << environment.getCols() << '\n';
        cout << "====================================================\n\n";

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

        cout << string(126, '-') << '\n';

        // 6. Test each exploration / learning-rate / gamma setup
        for (ExplorationStrategy strategy : strategies)
        {
            for (double alpha : learningRates)
            {
                for (double gamma : discountFactors)
                {
                    QLearningConfig config;

                    config.learningRate = alpha;
                    config.discountFactor = gamma;
                    config.explorationStrategy = strategy;

                    // Fair exploration comparison:
                    // Both strategies start at epsilon = 0.1.
                    config.initialEpsilon = 0.1;

                    config.minimumEpsilon = 0.01;
                    config.epsilonDecay = 0.999;

                    config.episodes = episodes;
                    config.maxStepsPerEpisode = maxStepsPerEpisode;

                    config.evaluationInterval = evaluationInterval;
                    config.evaluationEpisodes = evaluationEpisodes;
                    config.convergenceWindows = convergenceWindows;
                    config.convergenceThreshold = convergenceThreshold;

                    // Accumulate results across random seeds.
                    double totalConvergence = 0.0;
                    double totalSuccessRate = 0.0;
                    double totalReward = 0.0;
                    double totalPathLength = 0.0;

                    int convergedRuns = 0;

                    // 7. Run each random seed
                    for (unsigned int seed : seeds)
                    {
                        ExperimentResult result = runExperiment(environment, config, seed);

                        if (result.convergenceEpisode != -1)
                        {
                            totalConvergence += result.convergenceEpisode;
                            convergedRuns++;
                        }

                        totalSuccessRate += result.successRate;
                        totalReward += result.averageReward;
                        totalPathLength += result.averagePathLength;

                        // 8. Write this individual run to the CSV
                        string strategyName =
                            (strategy == ExplorationStrategy::ConstantEpsilon)
                            ? "Constant"
                            : "Decaying";

                        csvFile
                            << environmentName << ','
                            << strategyName << ','
                            << alpha << ','
                            << gamma << ','
                            << seed << ','
                            << result.convergenceEpisode << ','
                            << result.successRate << ','
                            << result.averageReward << ','
                            << result.averagePathLength;

                        // Calculate average training reward for each window.
                        for (int start = 0; start < episodes; start += rewardWindowSize)
                        {
                            size_t windowStart = static_cast<size_t>(start);

                            size_t windowEnd = min(windowStart + static_cast<size_t>(rewardWindowSize), result.trainingRewards.size());

                            double windowTotal = 0.0;

                            for (size_t i = windowStart; i < windowEnd; i++)
                            {
                                windowTotal += result.trainingRewards[i];
                            }

                            double windowAverage =
                                (windowEnd > windowStart)
                                ? windowTotal / (windowEnd - windowStart)
                                : 0.0;

                            csvFile << ',' << windowAverage;
                        }

                        csvFile << '\n';
                    }

                    // 9. Calculate averages across random seeds
                    double averageConvergence =
                        (convergedRuns > 0)
                        ? totalConvergence / convergedRuns
                        : -1.0;

                    double averageSuccessRate = totalSuccessRate / seeds.size();

                    double averageReward = totalReward / seeds.size();

                    double averagePathLength = totalPathLength / seeds.size();

                    // 10. Print the averaged results
                    string strategyName =
                        (strategy == ExplorationStrategy::ConstantEpsilon)
                        ? "Constant"
                        : "Decaying";

                    cout << left
                         << setw(18) << strategyName
                         << setw(12) << alpha
                         << setw(12) << gamma
                         << setw(18) << averageConvergence
                         << setw(15) << fixed << setprecision(2)
                         << averageSuccessRate
                         << setw(18) << averageReward
                         << setw(18) << averagePathLength
                         << setw(15)
                         << (to_string(convergedRuns) + "/" + to_string(seeds.size()))
                         << '\n';
                }
            }
        }
    }

    // 11. Finish
    csvFile.close();

    cout << "\nAll experiments completed.\n";
    cout << "CSV results saved to: " << outputPath << '\n';

    return 0;
}
