"""Lookup features must preserve the original line-scanning evaluation."""

import unittest

import numpy as np

import helpers
from agents.student_agent import BitBoardCodec, StudentAgent
from constants import BOARD_SIZE, OBSTACLE, WIN_LENGTH


class ReferenceLineCounter:
    def count_lines(
        self,
        my_top_view: int,
        opp_top_view: int,
        my_vulnerable_top_view: int,
        opp_vulnerable_top_view: int,
        my_large: int,
        opp_large: int,
    ) -> tuple[int, int, int, int, int, int]:
        """
        Count both players' lines and returns diff between "me" and "opponent".

        Large enemy pieces block line features, but never the control count.

        Vulnerable masks contain visible pieces coverable by enemy reserves.
        """
        counter = [0] * (WIN_LENGTH + 1)
        vulnerable_twos = vulnerable_threes = 0
        control = 0

        for line in self.valid_lines:
            my_count = (my_top_view & line).bit_count()
            opp_count = (opp_top_view & line).bit_count()
            control += my_count - opp_count

            if not opp_large & line:
                counter[my_count] += 1
                if my_vulnerable_top_view & line:
                    if my_count == 2:
                        vulnerable_twos += 1
                    elif my_count == 3:
                        vulnerable_threes += 1

            if not my_large & line:
                counter[opp_count] -= 1
                if opp_vulnerable_top_view & line:
                    if opp_count == 2:
                        vulnerable_twos -= 1
                    elif opp_count == 3:
                        vulnerable_threes -= 1

        return counter[1], counter[2], counter[3], vulnerable_twos, vulnerable_threes, control


class LineFeatureTests(unittest.TestCase):
    def test_lookup_matches_line_scan_and_official_winner(self):
        rng = np.random.default_rng(3701)
        agent = StudentAgent()
        reference = ReferenceLineCounter()
        self.assertEqual(len(agent.bitboard_to_features), 1 << 16)
        for obstacle in range(16):
            for _ in range(64):
                board = rng.integers(0, 3, size=(4, 4, 3), dtype=np.int8)
                board[obstacle // 4, obstacle % 4] = OBSTACLE
                reserves = rng.integers(0, 4, size=(3, 3), dtype=np.int8)
                reserves[0] = 0
                for player in (1, 2):
                    opponent = 3 - player
                    state = BitBoardCodec.serialize(board, reserves, player, opponent)
                    agent.scan_board(state)
                    reference.valid_lines = [
                        sum(1 << (2 * (r * BOARD_SIZE + c)) for r, c in line)
                        for line in helpers.LINES[WIN_LENGTH]
                        if (obstacle // 4, obstacle % 4) not in line
                    ]
                    small, medium, large, opp_small, opp_medium, opp_large = state.visible_layers()
                    vulnerable = (
                        (small | medium)
                        if reserves[opponent, 2]
                        else (small if reserves[opponent, 1] else 0)
                    )
                    opp_vulnerable = (
                        (opp_small | opp_medium)
                        if reserves[player, 2]
                        else (opp_small if reserves[player, 1] else 0)
                    )
                    args = (
                        small | medium | large,
                        opp_small | opp_medium | opp_large,
                        vulnerable,
                        opp_vulnerable,
                        large,
                        opp_large,
                    )
                    self.assertEqual(agent.count_lines(*args), reference.count_lines(*args))
                    for moved in (False, True):
                        self.assertEqual(
                            agent.check_winner(state, player, opponent, moved),
                            helpers.check_winner(board, player if moved else opponent),
                        )


if __name__ == "__main__":
    unittest.main()
