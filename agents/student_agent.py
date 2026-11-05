import time
from math import inf

import numpy as np
from numpy.typing import NDArray

import helpers
from agents.agent import Agent
from constants import WIN_LENGTH
from helpers import Move
from store import register_agent


@register_agent("student_agent")  # do not change this string
class StudentAgent(Agent):
    def __init__(self) -> None:
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(
        self,
        board: NDArray[np.int8],
        reserves: NDArray[np.int8],
        player: int,
        opponent: int,
    ) -> Move | None:
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        _start = time.perf_counter()

        next_moves = helpers.get_valid_moves(board, reserves, player, True)
        best_score, best_move = -inf, next_moves[0]

        # only look 1 layer deep
        for move in next_moves:
            # play the move to get new state
            new_board, new_reserves = helpers.copy_state(board, reserves)
            helpers.execute_move(new_board, new_reserves, player, move, True)

            # evaluate new state
            score = self.eval(new_board, player)
            if score > best_score:
                best_score, best_move = score, move

        return best_move

    def eval(self, board: NDArray[np.int8], player: int) -> float:
        owners, _ = helpers.top_view(board)
        score = 0.0
        weights = [0, 1, 10, 100, inf]

        for line in helpers.LINES[WIN_LENGTH]:
            me = 0
            them = 0

            for r, c in line:
                owner = owners[r, c]

                if owner == player:
                    me += 1
                else:
                    them += 1

                score += weights[me] - weights[them]

        return score
