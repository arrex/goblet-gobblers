"""Search keys retain the complete position without NumPy state copies."""

import unittest
from dataclasses import fields, replace
from math import inf
from unittest.mock import patch

import helpers
from agents.student_agent import BitBoardSerde, StudentAgent


class BitboardSearchTests(unittest.TestCase):
    def setUp(self):
        self.board, self.reserves, _, _ = helpers.new_game(4)
        self.state = BitBoardSerde.serialize(self.board, self.reserves, 1, 2)
        self.agent = StudentAgent()
        self.agent.cutoff = 0.05

    def test_keys_distinguish_every_state_field_and_player(self):
        original = self.agent.get_cache_keys(self.state, 1, True, 2)
        for field in fields(self.state):
            # Flip a low bit even in hidden layers: keys must retain those pieces too.
            changed = replace(self.state, **{field.name: getattr(self.state, field.name) ^ 1})
            with self.subTest(field=field.name):
                actual = self.agent.get_cache_keys(changed, 1, True, 2)
                self.assertNotEqual(original[0], actual[0])
                self.assertNotEqual(original[1], actual[1])
        for player, max_turn in ((2, True), (1, False)):
            actual = self.agent.get_cache_keys(self.state, player, max_turn, 2)
            self.assertNotEqual(original[0], actual[0])
            self.assertNotEqual(original[1], actual[1])

    def test_depth_changes_score_key_but_preserves_move_hint(self):
        shallow = self.agent.get_cache_keys(self.state, 1, True, 1)
        deep = self.agent.get_cache_keys(self.state, 1, True, 3)
        self.assertNotEqual(shallow[0], deep[0])
        self.assertEqual(shallow[1], deep[1])

    def test_hint_then_four_killers_are_searched_without_duplicates(self):
        legal = self.state.get_valid_moves(True, True)
        for hint in (legal[-5], legal[-1]):
            with self.subTest(hint=hint):
                agent = StudentAgent()
                agent.deadline = inf
                agent.killer_moves[0] = [legal[-1], legal[-2], legal[-3], legal[-4]]
                _, hint_key = agent.get_cache_keys(self.state, 1, True, 1)
                agent.move_hints[hint_key] = hint
                searched = []
                do_move = type(self.state).do_move

                def track_move(state, move, player_turn):
                    searched.append(move)
                    return do_move(state, move, player_turn)

                with (
                    patch.object(type(self.state), "do_move", track_move),
                    patch.object(agent, "eval", return_value=0),
                    patch.object(agent, "check_winner", return_value=0),
                ):
                    agent.minimax(1, 2, True, 0, 1, -inf, inf, self.state)
                preferred = list(dict.fromkeys([hint, legal[-1], legal[-2], legal[-3], legal[-4]]))
                self.assertEqual(searched, preferred + [m for m in legal if m not in preferred])

    def test_cutoffs_keep_four_recent_distinct_killers_and_ignore_illegal_ones(self):
        legal = self.state.get_valid_moves(True, True)
        _, _, obstacle, _ = helpers.new_game(4)
        illegal = helpers.Move(None, obstacle, 2)
        self.agent.deadline = inf
        self.agent.killer_moves[0] = [illegal, legal[-1]]
        # A low beta forces a cutoff on the first legal move, skipping the illegal killer.
        with patch.object(self.agent, "eval", return_value=0):
            self.agent.minimax(1, 2, True, 0, 1, -inf, -1, self.state)
        self.assertEqual(self.agent.killer_moves[0], [legal[-1], illegal])

        # A different first move pushes out the oldest; repeated cutoffs stay distinct.
        for move in (legal[-2], legal[-3], legal[-4], legal[-5], legal[-5]):
            self.agent.tt.clear()
            _, hint_key = self.agent.get_cache_keys(self.state, 1, True, 1)
            self.agent.move_hints[hint_key] = move
            with patch.object(self.agent, "eval", return_value=0):
                self.agent.minimax(1, 2, True, 0, 1, -inf, -1, self.state)
        self.assertEqual(self.agent.killer_moves[0], [legal[-5], legal[-4], legal[-3], legal[-2]])

    def test_search_avoids_array_copies_and_array_keys(self):
        expected_board, expected_reserves = self.board.copy(), self.reserves.copy()
        with (
            patch.object(helpers, "copy_state", side_effect=AssertionError("array copy")),
            patch.object(helpers, "state_key", side_effect=AssertionError("array key")),
        ):
            move = self.agent.step(self.board, self.reserves, 1, 2)
        self.assertIn(move, helpers.get_valid_moves(self.board, self.reserves, 1, True))
        self.assertTrue((self.board == expected_board).all())
        self.assertTrue((self.reserves == expected_reserves).all())


if __name__ == "__main__":
    unittest.main()
