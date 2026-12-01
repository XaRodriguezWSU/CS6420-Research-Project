#define CATCH_CONFIG_MAIN // Tells Catch2 to provide a main() function
#include <catch2/catch_all.hpp>
#include <fstream>
#include <string>
#include <array>
#include <stdexcept>
#include "alg_q_learning.h"

using namespace std;

// Test 1: Q-table initialization
TEST_CASE("Q-table initializes all values to zero", "[qlearning]")
{
    QLearningAgent agent(25);

    REQUIRE(agent.getQTable().size() == 25);

    for (const auto& row : agent.getQTable())
    {
        REQUIRE(row.size() == 4);

        for (double value : row)
        {
            CHECK(value == 0.0);
        }
    }
}

// Test 2: Q-value update
TEST_CASE("Q-value update follows the Q-Learning equation", "[qlearning]")
{
    QLearningAgent agent(4);

    // Give state 1 a known future Q-value of 10.
    agent.updateQValue(
        1,
        Action::Right,
        10.0,
        2,
        true,
        1.0,
        0.9
    );

    // Update state 0 using state 1's best future Q-value.
    agent.updateQValue(
        0,
        Action::Down,
        2.0,
        1,
        false,
        0.5,
        0.9
    );

    // Expected:
    // Q = 0 + 0.5 * [2 + 0.9(10) - 0]
    // Q = 5.5

    CHECK(agent.getQValue(0, Action::Down) == 5.5);
}

// Test 3: Terminal-state update
TEST_CASE("Terminal state update ignores future Q-values", "[qlearning]")
{
    QLearningAgent agent(4);

    // Give the next state a large Q-value.
    agent.updateQValue(
        1,
        Action::Right,
        100.0,
        2,
        true,
        1.0,
        0.9
    );

    // Update the current state with terminal = true.
    agent.updateQValue(
        0,
        Action::Down,
        5.0,
        1,
        true,
        1.0,
        0.9
    );

    // Since the next state is terminal, future Q-values must not contribute to the update.
    CHECK(agent.getQValue(0, Action::Down) == 5.0);
}

// Test 4: Exploitation
TEST_CASE("Epsilon zero selects the best-known action", "[qlearning]")
{
    QLearningAgent agent(4, 123);

    // Give the four actions different Q-values.
    agent.updateQValue(
        0, Action::Up, 1.0, 1, true, 1.0, 0.9
    );

    agent.updateQValue(
        0, Action::Down, 5.0, 1, true, 1.0, 0.9
    );

    agent.updateQValue(
        0, Action::Left, 2.0, 1, true, 1.0, 0.9
    );

    agent.updateQValue(
        0, Action::Right, 10.0, 1, true, 1.0, 0.9
    );

    // With epsilon = 0, the agent should always exploit.
    for (int i = 0; i < 100; i++)
    {
        CHECK(agent.chooseAction(0, 0.0) == Action::Right);
    }
}

// Test 5: Exploration
TEST_CASE("Epsilon one allows random action selection", "[qlearning]")
{
    QLearningAgent agent(4, 12345);

    // Make Up the best-known action.
    agent.updateQValue(
        0,
        Action::Up,
        10.0,
        1,
        true,
        1.0,
        0.9
    );

    std::array<int, 4> actionCounts = {0, 0, 0, 0};

    // With epsilon = 1, every selection should explore.
    for (int i = 0; i < 1000; i++)
    {
        Action action = agent.chooseAction(0, 1.0);

        actionCounts[static_cast<int>(action)]++;
    }

    // All four actions should appear in this sample.
    for (int count : actionCounts)
    {
        CHECK(count > 0);
    }

    // The agent should sometimes select actions other
    // than its best-known action (Up).
    int nonBestActions = actionCounts[1] + actionCounts[2] + actionCounts[3];

    CHECK(nonBestActions > 0);
}

// Test 6: Invalid state
TEST_CASE("Invalid state indexes are rejected", "[qlearning]")
{
    QLearningAgent agent(4);

    CHECK_THROWS_AS(
        agent.getQValue(-1, Action::Up),
        std::out_of_range
    );

    CHECK_THROWS_AS(
        agent.getQValue(4, Action::Up),
        std::out_of_range
    );

    CHECK_THROWS_AS(
        agent.chooseAction(5, 0.5),
        std::out_of_range
    );
}

// Test 7: Agent training
TEST_CASE("Q-Learning agent learns to navigate a simple grid", "[qlearning]")
{
    // Create a simple 2x2 environment.
    GridWorld environment(
        2,
        2,
        {0, 0},
        {1, 1}
    );

    QLearningConfig config;

    config.learningRate = 0.2;
    config.discountFactor = 0.9;

    config.explorationStrategy = ExplorationStrategy::DecayingEpsilon;

    config.initialEpsilon = 1.0;
    config.minimumEpsilon = 0.02;
    config.epsilonDecay = 0.995;

    config.episodes = 5000;
    config.maxStepsPerEpisode = 30;

    config.evaluationEpisodes = 200;
    config.evaluationInterval = 100;

    config.convergenceThreshold = 0.95;
    config.convergenceWindows = 3;

    // Run the experiment with a fixed random seed.
    ExperimentResult result = runExperiment(environment, config, 12345);

    // The agent should successfully learn the task.
    CHECK(result.successRate >= 0.95);

    // The agent should have completed training episodes.
    CHECK_FALSE(result.trainingRewards.empty());

    // Successful paths should have a positive length.
    CHECK(result.averagePathLength > 0.0);

    // The average reward should be a valid finite number.
    CHECK(std::isfinite(result.averageReward));
}

// Test 8: Invalid configuration

TEST_CASE("Invalid learning configurations are rejected", "[qlearning]")
{
    GridWorld environment(
        2,
        2,
        {0, 0},
        {1, 1}
    );

    QLearningConfig config;

    SECTION("Learning rate cannot be zero")
    {
        config.learningRate = 0.0;

        CHECK_THROWS_AS(
            runExperiment(environment, config),
            std::invalid_argument
        );
    }

    SECTION("Discount factor cannot exceed one")
    {
        config.discountFactor = 1.5;

        CHECK_THROWS_AS(
            runExperiment(environment, config),
            std::invalid_argument
        );
    }

    SECTION("Epsilon cannot exceed one")
    {
        config.initialEpsilon = 1.5;

        CHECK_THROWS_AS(
            runExperiment(environment, config),
            std::invalid_argument
        );
    }

    SECTION("Episode count must be positive")
    {
        config.episodes = 0;

        CHECK_THROWS_AS(
            runExperiment(environment, config),
            std::invalid_argument
        );
    }
}


// --------------------------------------------------
// Test 9: Normal movement
// --------------------------------------------------

TEST_CASE("GridWorld handles valid movement",
          "[gridworld]")
{
    GridWorld environment(
        3,
        3,
        {0, 0},
        {2, 2}
    );

    StepResult result =
        environment.step({0, 0}, Action::Right);

    CHECK(result.nextState == Position{0, 1});
    CHECK(result.reward == -1.0);
    CHECK_FALSE(result.reachedGoal);
    CHECK_FALSE(result.hitObstacle);
    CHECK_FALSE(result.hitBoundary);
}

// Test 10: Obstacles and boundaries
TEST_CASE("GridWorld prevents movement into obstacles and boundaries", "[gridworld]")
{
    GridWorld environment(
        3,
        3,
        {0, 0},
        {2, 2},
        {{0, 1}}
    );

    SECTION("Movement into an obstacle")
    {
        StepResult result = environment.step({0, 0}, Action::Right);

        CHECK(result.nextState == Position{0, 0});
        CHECK(result.reward == -5.0);
        CHECK(result.hitObstacle);
        CHECK_FALSE(result.hitBoundary);
        CHECK_FALSE(result.reachedGoal);
    }

    SECTION("Movement outside the grid")
    {
        StepResult result = environment.step({0, 0}, Action::Up);

        CHECK(result.nextState == Position{0, 0});
        CHECK(result.reward == -5.0);
        CHECK(result.hitBoundary);
        CHECK_FALSE(result.hitObstacle);
        CHECK_FALSE(result.reachedGoal);
    }
}

// Test 11: Invalid environment configuration
TEST_CASE("GridWorld rejects invalid configurations", "[gridworld]")
{
    SECTION("Grid dimensions must be positive")
    {
        CHECK_THROWS_AS(
            GridWorld(0, 5, {0, 0}, {0, 4}),
            std::invalid_argument
        );
    }

    SECTION("Start must be inside the grid")
    {
        CHECK_THROWS_AS(
            GridWorld(5, 5, {-1, 0}, {4, 4}),
            std::invalid_argument
        );
    }

    SECTION("Goal cannot be an obstacle")
    {
        CHECK_THROWS_AS(
            GridWorld(5, 5, {0, 0}, {4, 4}, {{4, 4}}),
            std::invalid_argument
        );
    }
}