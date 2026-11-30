"""Bitboard move generation must match the helper's complete ordered move list."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

import constants
import helpers
from agents.student_agent import BitBoardCodec, StudentAgent
from constants import BOARD_SIZE, LARGE, MEDIUM, OBSTACLE, SMALL


class BitboardMoveParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = StudentAgent()

    def assert_moves_match(self, board, reserves):
        for root_player in (1, 2):
            state = BitBoardCodec.serialize(board, reserves, root_player, 3 - root_player)
            for mover in (1, 2):
                for allow_moves in (False, True, None):
                    expected = helpers.get_valid_moves(board, reserves, mover, allow_moves)
                    actual = state.get_valid_moves(
                        mover == root_player,
                        allow_moves=allow_moves,
                        bitboard_index=self.agent.bitboard_index,
                        move_library=self.agent.move_library,
                    )
                    self.assertEqual(
                        actual,
                        expected,
                        f"root={root_player}, mover={mover}, allow_moves={allow_moves}, "
                        f"board={board.tolist()}, reserves={reserves.tolist()}",
                    )

    def test_agent_owns_complete_indexes_and_reuses_move_instances(self):
        self.assertEqual(len(self.agent.bitboard_index), 1 << (BOARD_SIZE * BOARD_SIZE))
        self.assertEqual(len(self.agent.move_library), 768)
        for mask, entry in self.agent.bitboard_index.items():
            cells = entry.cells
            self.assertEqual(list(cells), sorted(cells))
            self.assertEqual(mask, sum(1 << (2 * (r * BOARD_SIZE + c)) for r, c in cells))

        board, reserves, _, _ = helpers.new_game(4)
        state = BitBoardCodec.serialize(board, reserves, 1, 2)
        moves = state.get_valid_moves(
            True, bitboard_index=self.agent.bitboard_index, move_library=self.agent.move_library
        )
        for move in moves:
            self.assertIs(move, self.agent.move_library[(move.src, move.dest, move.size)])

    def test_every_pair_of_source_and_destination_stacks(self):
        # All 27 stacks include covered own/enemy pieces and every visible size.
        stacks = list(product((0, 1, 2), repeat=3))
        reserves = np.array([[0, 0, 0], [1, 0, 2], [0, 2, 1]], dtype=np.int8)
        for source, destination in product(stacks, repeat=2):
            board = np.zeros((BOARD_SIZE, BOARD_SIZE, 3), dtype=np.int8)
            board[0, 0] = source
            board[0, 1] = destination
            board[-1, -1] = OBSTACLE
            self.assert_moves_match(board, reserves)

    def test_every_reserve_availability_combination(self):
        board = np.zeros((BOARD_SIZE, BOARD_SIZE, 3), dtype=np.int8)
        board[0, 0, SMALL] = 1
        board[0, 1, MEDIUM] = 2
        board[1, 0, LARGE] = 1
        board[1, 1] = (2, 1, 2)
        board[-1, -1] = OBSTACLE
        for counts in product((0, 2), repeat=6):
            reserves = np.zeros((3, 3), dtype=np.int8)
            reserves[1:] = np.array(counts, dtype=np.int8).reshape(2, 3)
            self.assert_moves_match(board, reserves)

    def test_random_stacks_and_every_obstacle_cell(self):
        rng = np.random.default_rng(782)
        for obstacle in range(BOARD_SIZE * BOARD_SIZE):
            for _ in range(32):
                board = rng.integers(0, 3, size=(BOARD_SIZE, BOARD_SIZE, 3), dtype=np.int8)
                board[obstacle // BOARD_SIZE, obstacle % BOARD_SIZE] = OBSTACLE
                reserves = rng.integers(0, 4, size=(3, 3), dtype=np.int8)
                self.assert_moves_match(board, reserves)

    def test_empty_full_and_obstacle_only_boards(self):
        reserves = np.zeros((3, 3), dtype=np.int8)
        for owner in (0, 1, 2, OBSTACLE):
            board = np.full((BOARD_SIZE, BOARD_SIZE, 3), owner, dtype=np.int8)
            self.assert_moves_match(board, reserves)

    def test_default_movement_rule(self):
        board, reserves, _, _ = helpers.new_game(4)
        board[0, 0] = (1, 2, 1)
        for allow_moves in (False, True):
            with patch.object(constants, "ALLOW_MOVES", allow_moves):
                self.assert_moves_match(board, reserves)

    def test_legal_playouts_with_incrementally_updated_state(self):
        for allow_moves, win_length in product((False, True), (3, 4)):
            for seed in range(16):
                board, reserves, _, _ = helpers.new_game(seed)
                states = {
                    player: BitBoardCodec.serialize(board, reserves, player, 3 - player)
                    for player in (1, 2)
                }
                rng = np.random.default_rng(seed + 82)
                for ply in range(64):
                    self.assert_moves_match(board, reserves)
                    mover = 1 + ply % 2
                    expected = helpers.get_valid_moves(board, reserves, mover, allow_moves)
                    for root_player, state in states.items():
                        self.assertEqual(
                            state.get_valid_moves(
                                mover == root_player,
                                allow_moves=allow_moves,
                                bitboard_index=self.agent.bitboard_index,
                                move_library=self.agent.move_library,
                            ),
                            expected,
                        )
                        self.assertEqual(
                            state,
                            BitBoardCodec.serialize(board, reserves, root_player, 3 - root_player),
                        )
                    if not expected:
                        break
                    move = expected[int(rng.integers(len(expected)))]
                    self.assertTrue(
                        helpers.check_move_validity(board, reserves, mover, move, allow_moves)
                    )
                    for player in (1, 2):
                        states[player] = states[player].do_move(move, mover == player)
                    helpers.execute_move(board, reserves, mover, move, allow_moves)
                    if helpers.check_winner(board, mover, win_length):
                        break


if __name__ == "__main__":
    unittest.main()
