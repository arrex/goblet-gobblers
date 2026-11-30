"""Search keys retain the complete position without NumPy state copies."""

import unittest
from dataclasses import fields, replace
from math import inf
from unittest.mock import patch

import helpers
from agents.student_agent import BitBoardCodec, Bound, StudentAgent, TTEntry


class BitboardSearchTests(unittest.TestCase):
    def setUp(self):
        self.board, self.reserves, _, _ = helpers.new_game(4)
        self.state = BitBoardCodec.serialize(self.board, self.reserves, 1, 2)
        self.agent = StudentAgent()
        self.agent.cutoff = 0.05

    def test_keys_distinguish_every_state_field_and_player(self):
        original = self.agent.get_cache_key(self.state, 1, True)
        for field in fields(self.state):
            # Flip a low bit even in hidden layers: keys must retain those pieces too.
            changed = replace(self.state, **{field.name: getattr(self.state, field.name) ^ 1})
            with self.subTest(field=field.name):
                actual = self.agent.get_cache_key(changed, 1, True)
                self.assertNotEqual(original, actual)
        for player, max_turn in ((2, True), (1, False)):
            actual = self.agent.get_cache_key(self.state, player, max_turn)
            self.assertNotEqual(original, actual)

    def test_cache_retains_the_deepest_result_for_each_position(self):
        key = self.agent.get_cache_key(self.state, 1, True)
        move = self.state.get_valid_moves(
            True,
            allow_moves=True,
            bitboard_index=self.agent.bitboard_index,
            move_library=self.agent.move_library,
        )[0]
        shallow = TTEntry(None, 0, 10, Bound.EXACT)
        deep = TTEntry(move, 3, 20, Bound.LOWER)
        for entry in (shallow, deep, shallow):
            self.agent.store_tt_entry(key, entry)
        self.assertEqual(len(self.agent.tt), 1)
        self.assertIs(self.agent.tt[key], deep)

    def test_full_cache_updates_existing_positions_without_eviction(self):
        self.agent.TT_CACHE_CAP = 2
        entry = TTEntry(None, 1, 0, Bound.EXACT)
        for key in (b"first", b"second", b"first", b"third"):
            self.agent.store_tt_entry(key, entry)
        self.assertEqual(list(self.agent.tt), [b"second", b"third"])
        self.assertEqual(self.agent.tt_stats.evictions, 1)

    def test_matching_depth_scores_and_bounds_can_return_from_cache(self):
        move = self.state.get_valid_moves(
            True,
            allow_moves=True,
            bitboard_index=self.agent.bitboard_index,
            move_library=self.agent.move_library,
        )[-1]
        for bound, score in ((Bound.EXACT, 7), (Bound.LOWER, 10), (Bound.UPPER, -10)):
            with self.subTest(bound=bound):
                agent = StudentAgent()
                agent.deadline = inf
                key = agent.get_cache_key(self.state, 1, True)
                agent.tt[key] = TTEntry(move, 1, score, bound)
                with patch.object(agent, "eval", side_effect=AssertionError("cached search")):
                    result = agent.minimax(1, 2, True, 0, 1, -10, 10, self.state)
                self.assertEqual(result, (move, score))
                self.assertEqual(agent.tt_stats.depth_hits, 1)
                self.assertEqual(agent.tt_stats.returns, 1)

    def test_other_depths_supply_a_move_but_never_a_score_or_bound(self):
        move = self.state.get_valid_moves(
            True,
            allow_moves=True,
            bitboard_index=self.agent.bitboard_index,
            move_library=self.agent.move_library,
        )[-1]
        for depth in (0, 2):
            for bound, score in ((Bound.EXACT, 999), (Bound.LOWER, 999), (Bound.UPPER, -999)):
                with self.subTest(depth=depth, bound=bound):
                    agent = StudentAgent()
                    agent.deadline = inf
                    key = agent.get_cache_key(self.state, 1, True)
                    agent.tt[key] = TTEntry(move, depth, score, bound)
                    with patch.object(agent, "eval", return_value=0) as evaluate:
                        result = agent.minimax(1, 2, True, 0, 1, -10, 10, self.state)
                    self.assertEqual(result, (move, 0))
                    self.assertGreater(evaluate.call_count, 1)
                    self.assertEqual(agent.tt_stats.depth_hits, 0)

    def test_winning_scores_keep_the_requested_depth_bonus(self):
        board = self.board.copy()
        board[0, :3, 2] = 1
        state = BitBoardCodec.serialize(board, self.reserves, 1, 2)
        self.agent.deadline = inf
        for depth in (1, 2, 1):
            _, score = self.agent.minimax(1, 2, True, 0, depth, -inf, inf, state)
            self.assertEqual(score, 999_999 + depth - 1)

    def test_hint_then_four_killers_are_searched_without_duplicates(self):
        legal = self.state.get_valid_moves(
            True,
            allow_moves=True,
            bitboard_index=self.agent.bitboard_index,
            move_library=self.agent.move_library,
        )
        for hint in (legal[-5], legal[-1]):
            with self.subTest(hint=hint):
                agent = StudentAgent()
                agent.deadline = inf
                agent.killer_moves[0] = [legal[-1], legal[-2], legal[-3], legal[-4]]
                key = agent.get_cache_key(self.state, 1, True)
                agent.tt[key] = TTEntry(hint, 2, 0, Bound.EXACT)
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
        legal = self.state.get_valid_moves(
            True,
            allow_moves=True,
            bitboard_index=self.agent.bitboard_index,
            move_library=self.agent.move_library,
        )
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
            key = self.agent.get_cache_key(self.state, 1, True)
            self.agent.tt[key] = TTEntry(move, 2, 0, Bound.EXACT)
            with patch.object(self.agent, "eval", return_value=0):
                self.agent.minimax(1, 2, True, 0, 1, -inf, -1, self.state)
        self.assertEqual(self.agent.killer_moves[0], [legal[-5], legal[-4], legal[-3], legal[-2]])

    def test_history_orders_only_remaining_moves_with_stable_ties_for_both_sides(self):
        for max_turn, depth_left in ((True, 1), (True, 2), (False, 1), (False, 2)):
            with self.subTest(max_turn=max_turn, depth_left=depth_left):
                agent = StudentAgent()
                agent.deadline = inf
                legal = self.state.get_valid_moves(
                    max_turn,
                    allow_moves=True,
                    bitboard_index=self.agent.bitboard_index,
                    move_library=self.agent.move_library,
                )
                hint, killer = legal[-3], legal[-4]
                agent.killer_moves[0] = [killer]
                agent.tt[agent.get_cache_key(self.state, 1, max_turn)] = TTEntry(
                    hint, 3, 0, Bound.EXACT
                )
                agent.history[max_turn] = {
                    (move.src, move.dest, move.size): 100 for move in legal[-2:]
                }
                other_move = legal[0]
                agent.history[not max_turn] = {
                    (other_move.src, other_move.dest, other_move.size): 200
                }
                searched = []
                do_move = type(self.state).do_move

                def track_move(state, move, player_turn):
                    searched.append(move)
                    return do_move(state, move, player_turn)

                search = agent.minimax
                with (
                    patch.object(type(self.state), "do_move", track_move),
                    patch.object(agent, "minimax", return_value=(None, 0)),
                    patch.object(agent, "check_winner", return_value=0),
                ):
                    search(1, 2, max_turn, 0, depth_left, -inf, inf, self.state)
                preferred = [hint, killer]
                if depth_left > 1:
                    preferred += [legal[-2], legal[-1]]
                self.assertEqual(searched, preferred + [m for m in legal if m not in preferred])

    def test_history_rewards_cutoffs_by_depth_for_both_sides_and_caps_scores(self):
        for max_turn in (True, False):
            for initial, expected in ((0, 9), (16_380, 16_384)):
                with self.subTest(max_turn=max_turn, initial=initial):
                    agent = StudentAgent()
                    agent.deadline = inf
                    first = self.state.get_valid_moves(
                        max_turn,
                        allow_moves=True,
                        bitboard_index=self.agent.bitboard_index,
                        move_library=self.agent.move_library,
                    )[0]
                    key = (first.src, first.dest, first.size)
                    if initial:
                        agent.history[max_turn][key] = initial
                    winner = 1 if max_turn else 2
                    with patch.object(agent, "check_winner", return_value=winner):
                        agent.minimax(1, 2, max_turn, 0, 3, -1, 1, self.state)
                    self.assertEqual(agent.history[max_turn], {key: expected})
                    self.assertEqual(agent.history[not max_turn], {})

    def test_history_resets_each_turn_but_survives_deepening(self):
        move = self.state.get_valid_moves(
            True,
            allow_moves=True,
            bitboard_index=self.agent.bitboard_index,
            move_library=self.agent.move_library,
        )[0]

        key = (move.src, move.dest, move.size)

        def search(*args):
            depth = args[4]
            if depth == 1:
                self.assertEqual(self.agent.history, {True: {}, False: {}})
                self.agent.history[True][key] = 4
                self.agent.history[False][key] = 9
                return move, 0
            self.assertEqual(self.agent.history, {True: {key: 4}, False: {key: 9}})
            raise TimeoutError

        with (
            patch("agents.student_agent.time.perf_counter", return_value=0),
            patch.object(self.agent, "minimax", side_effect=search),
        ):
            for _ in range(2):
                self.assertEqual(self.agent.step(self.board, self.reserves, 1, 2), move)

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

    def test_expiry_during_evaluation_skips_leaf_cache_write(self):
        self.agent.deadline = 1
        clock = [0]

        def slow_eval(state):
            clock[0] = 2
            return 0

        with (
            patch("agents.student_agent.time.perf_counter", side_effect=lambda: clock[0]),
            patch.object(self.agent, "eval", side_effect=slow_eval),
            patch.object(self.agent, "store_tt_entry") as store,
        ):
            with self.assertRaises(TimeoutError):
                self.agent.minimax(1, 2, True, 0, 0, -inf, inf, self.state)
            store.assert_not_called()

    def test_expiry_in_child_skips_parent_bookkeeping_and_cache_write(self):
        self.agent.deadline = 1
        clock = [0]
        search = self.agent.minimax

        def slow_child(*args):
            clock[0] = 2
            return None, 0

        with (
            patch("agents.student_agent.time.perf_counter", side_effect=lambda: clock[0]),
            patch.object(self.agent, "minimax", side_effect=slow_child),
            patch.object(self.agent, "check_winner", return_value=0),
            patch.object(self.agent, "store_tt_entry") as store,
        ):
            with self.assertRaises(TimeoutError):
                search(1, 2, True, 0, 2, -inf, -1, self.state)
            store.assert_not_called()
        self.assertEqual(self.agent.killer_moves, {})

    def test_last_ply_evaluates_children_without_recursion_or_leaf_cache_entries(self):
        for max_turn in (True, False):
            with self.subTest(max_turn=max_turn):
                self.agent.tt.clear()
                self.agent.deadline = inf
                legal = self.state.get_valid_moves(
                    max_turn,
                    allow_moves=True,
                    bitboard_index=self.agent.bitboard_index,
                    move_library=self.agent.move_library,
                )
                search = self.agent.minimax
                with (
                    patch.object(self.agent, "minimax", side_effect=AssertionError("recursion")),
                    patch.object(self.agent, "check_winner", return_value=0),
                    patch.object(self.agent, "eval", side_effect=range(len(legal))) as evaluate,
                ):
                    result = search(1, 2, max_turn, 0, 1, -inf, inf, self.state)
                expected = (legal[-1], len(legal) - 1) if max_turn else (legal[0], 0)
                self.assertEqual(result, expected)
                self.assertEqual(evaluate.call_count, len(legal))
                self.assertEqual(len(self.agent.tt), 1)

    def test_expiry_in_direct_leaf_eval_skips_parent_bookkeeping_and_cache_write(self):
        self.agent.deadline = 1
        clock = [0]

        def slow_eval(state):
            clock[0] = 2
            return 0

        with (
            patch("agents.student_agent.time.perf_counter", side_effect=lambda: clock[0]),
            patch.object(self.agent, "check_winner", return_value=0),
            patch.object(self.agent, "eval", side_effect=slow_eval),
            patch.object(self.agent, "store_tt_entry") as store,
        ):
            with self.assertRaises(TimeoutError):
                self.agent.minimax(1, 2, True, 0, 1, -inf, -1, self.state)
            store.assert_not_called()
        self.assertEqual(self.agent.killer_moves, {})
        self.assertEqual(self.agent.history, {True: {}, False: {}})

    def test_timeout_keeps_move_from_last_completed_depth(self):
        move = self.state.get_valid_moves(
            True,
            allow_moves=True,
            bitboard_index=self.agent.bitboard_index,
            move_library=self.agent.move_library,
        )[-1]
        with (
            patch("agents.student_agent.time.perf_counter", return_value=0),
            patch.object(self.agent, "minimax", side_effect=[(move, 0), TimeoutError]) as search,
        ):
            actual = self.agent.step(self.board, self.reserves, 1, 2)
        self.assertEqual(actual, move)
        self.assertEqual([call.args[4] for call in search.call_args_list], [1, 2])


if __name__ == "__main__":
    unittest.main()
