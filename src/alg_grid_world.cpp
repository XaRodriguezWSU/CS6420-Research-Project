#include <iostream>
#include <fstream>
#include "alg_graphs.h"
#include <algorithm>
#include <stdexcept>

#include "alg_grid_world.h"

using namespace std;

// Constructor
GridWorld::GridWorld(
    int rows,
    int cols,
    Position start,
    Position goal,
    std::vector<Position> obstacles,
    double stepReward,
    double invalidMoveReward,
    double goalReward
)
    : rows(rows),
      cols(cols),
      start(start),
      goal(goal),
      obstacles(std::move(obstacles)),
      stepReward(stepReward),
      invalidMoveReward(invalidMoveReward),
      goalReward(goalReward)
{
    // Validate grid dimensions.
    if (rows <= 0 || cols <= 0)
    {
        throw std::invalid_argument("Grid dimensions must be positive.");
    }

    // Validate start and goal positions.
    if (!isWithinBounds(start) || !isWithinBounds(goal))
    {
        throw std::invalid_argument("Start and goal must be inside the grid.");
    }

    // Validate obstacle positions.
    for (Position obstacle : obstacles)
    {
        if (!isWithinBounds(obstacle))
        {
            throw std::invalid_argument("Obstacle must be inside the grid.");
        }
    }

    // Start and goal cannot be obstacles.
    if (isObstacle(start) || isObstacle(goal))
    {
        throw std::invalid_argument("Start and goal cannot be obstacles.");
    }
}

// Environment information
int GridWorld::getRows() const
{
    return rows;
}

int GridWorld::getCols() const
{
    return cols;
}

Position GridWorld::getStart() const
{
    return start;
}

Position GridWorld::getGoal() const
{
    return goal;
}

int GridWorld::getStateCount() const
{
    return rows * cols;
}

// Position validation
bool GridWorld::isWithinBounds(Position position) const
{
    return position.row >= 0 &&
           position.row < rows &&
           position.col >= 0 &&
           position.col < cols;
}

bool GridWorld::isObstacle(Position position) const
{
    return std::find(
        obstacles.begin(),
        obstacles.end(),
        position
    ) != obstacles.end();
}

bool GridWorld::isValidPosition(Position position) const
{
    return isWithinBounds(position) && !isObstacle(position);
}

bool GridWorld::isTerminal(Position position) const
{
    return position == goal;
}

// Convert between positions and state indexes
int GridWorld::toIndex(Position position) const
{
    if (!isWithinBounds(position))
    {
        throw std::out_of_range("Position is outside the grid.");
    }

    return position.row * cols + position.col;
}

Position GridWorld::fromIndex(int index) const
{
    if (index < 0 || index >= getStateCount())
    {
        throw std::out_of_range("State index is outside the grid.");
    }

    return {
        index / cols,
        index % cols
    };
}

// Available actions
const std::array<Action, 4>& GridWorld::getActions()
{
    static const std::array<Action, 4> actions = {
        Action::Up,
        Action::Down,
        Action::Left,
        Action::Right
    };

    return actions;
}

// Execute an action
StepResult GridWorld::step(Position currentState, Action action) const
{
    if (!isValidPosition(currentState))
    {
        throw std::invalid_argument("Current position is invalid.");
    }

    if (isTerminal(currentState))
    {
        throw std::logic_error("Cannot move after reaching the goal.");
    }

    Position nextState = currentState;

    // Determine the position resulting from the action.
    switch (action)
    {
        case Action::Up:
            nextState.row--;
            break;

        case Action::Down:
            nextState.row++;
            break;

        case Action::Left:
            nextState.col--;
            break;

        case Action::Right:
            nextState.col++;
            break;

        default:
            throw std::invalid_argument("Invalid action.");
    }

    // Check whether the movement leaves the grid.
    if (!isWithinBounds(nextState))
    {
        return {
            currentState,
            invalidMoveReward,
            false,
            false,
            true
        };
    }

    // Check whether the movement enters an obstacle.
    if (isObstacle(nextState))
    {
        return {
            currentState,
            invalidMoveReward,
            false,
            true,
            false
        };
    }

    // Check whether the agent reached the goal.
    bool reachedGoal = isTerminal(nextState);

    double reward = reachedGoal ? goalReward : stepReward;

    return {
        nextState,
        reward,
        reachedGoal,
        false,
        false
    };
}
