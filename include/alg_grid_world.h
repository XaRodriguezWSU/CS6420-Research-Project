
#ifndef ALG_GRID_WORLD_H
#define ALG_GRID_WORLD_H

#include <array>
#include <vector>

// Represents a position in the grid.
struct Position
{
    int row;
    int col;

    bool operator==(const Position& other) const
    {
        return row == other.row && col == other.col;
    }
};

// Represents the four possible movements.
enum class Action
{
    Up,
    Down,
    Left,
    Right
};

// Stores the result of an agent's movement.
struct StepResult
{
    Position nextState;
    double reward;

    bool reachedGoal;
    bool hitObstacle;
    bool hitBoundary;
};

// Represents the grid-world environment.
class GridWorld
{
private:

    int rows;
    int cols;

    Position start;
    Position goal;

    std::vector<Position> obstacles;

    double stepReward;
    double invalidMoveReward;
    double goalReward;

public:

    // Constructor
    GridWorld(
        int rows,
        int cols,
        Position start,
        Position goal,
        std::vector<Position> obstacles = {},
        double stepReward = -1.0,
        double invalidMoveReward = -5.0,
        double goalReward = 100.0
    );

    // Environment information
    int getRows() const;
    int getCols() const;

    Position getStart() const;
    Position getGoal() const;

    int getStateCount() const;

    // Position validation
    bool isWithinBounds(Position position) const;
    bool isObstacle(Position position) const;
    bool isValidPosition(Position position) const;
    bool isTerminal(Position position) const;

    // Convert between grid positions and integer state indexes
    int toIndex(Position position) const;
    Position fromIndex(int index) const;

    // Available actions
    static const std::array<Action, 4>& getActions();

    // Execute an action and return its result
    StepResult step(Position currentState, Action action) const;
};

#endif
