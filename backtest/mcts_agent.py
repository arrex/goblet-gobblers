"""MCTS baseline: Monte Carlo Tree Search (UCT) with random rollouts and decisive moves.

A statistical agent: it estimates how good each move is by playing many random games to the end
and counting how often they are won. It uses a fixed number of simulations per move
(ITERATIONS), not a time budget, so it plays at the same strength on every computer.

Play against it:
    python simulator.py --player_1 student_agent --player_2 agents/mcts_agent.py --autoplay --strict

Seed: by default every game uses a fresh random seed. Set the environment variable BASELINE_SEED
to an integer to replay the same games.
"""
from __future__ import annotations

import math
import os
import random
import time

from agents.agent import Agent
from helpers import Move, LINES
from store import register_agent
import constants

ITERATIONS = 500
EXPLORATION = 1.0
TIME_CAP = 1.5
FULL = 0xFFFF


def from_arrays(board, reserves):
    """Convert the referee's numpy arrays to (bb, res, obstacle_mask)."""
    bb, obs = [0] * 6, 0
    for r in range(4):
        for c in range(4):
            bit = 1 << (r * 4 + c)
            for s in range(3):
                v = board[r, c, s]
                if v == 1:
                    bb[s] |= bit
                elif v == 2:
                    bb[3 + s] |= bit
                elif v == 3:
                    obs |= bit
    res = [int(reserves[1, s]) for s in range(3)] + [int(reserves[2, s]) for s in range(3)]
    return bb, res, obs


def line_masks(win_length, obs):
    """Bit masks of the winning lines; lines through the obstacle can never be completed, so they are left out."""
    masks = []
    for line in LINES[win_length]:
        m = sum(1 << (r * 4 + c) for r, c in line)
        if not m & obs:
            masks.append(m)
    return masks


def tops(bb):
    """Return (top1, top2): the cells whose top piece belongs to player 1 / player 2."""
    s1, m1, l1, s2, m2, l2 = bb
    any_l = l1 | l2
    any_ml = m1 | m2 | any_l
    return l1 | (m1 & ~any_l) | (s1 & ~any_ml), l2 | (m2 & ~any_l) | (s2 & ~any_ml)


def winner_after(bb, mover, lines):
    """The winner right after `mover` moved (0 if none). The opponent's line is checked first."""
    top1, top2 = tops(bb)
    mine, theirs = (top1, top2) if mover == 1 else (top2, top1)
    for m in lines:
        if theirs & m == m:
            return 3 - mover
    for m in lines:
        if mine & m == m:
            return mover
    return 0


def gen_moves(bb, res, obs, player, allow_moves):
    """Every legal move of `player`, as (src, dest, size) tuples."""
    s1, m1, l1, s2, m2, l2 = bb
    any_l = l1 | l2
    any_ml = m1 | m2 | any_l
    free = FULL & ~obs
    dest = (free & ~(s1 | s2 | any_ml), free & ~any_ml, free & ~any_l)
    k = 0 if player == 1 else 3
    moves = []
    for s in (0, 1, 2):
        if res[k + s]:
            d = dest[s]
            while d:
                low = d & -d
                moves.append((-1, low.bit_length() - 1, s))
                d ^= low
    if allow_moves:
        own_top = (bb[k] & ~any_ml, bb[k + 1] & ~any_l, bb[k + 2])
        for s in (0, 1, 2):
            src = own_top[s]
            while src:
                sb = src & -src
                src ^= sb
                si = sb.bit_length() - 1
                d = dest[s] & ~sb
                while d:
                    low = d & -d
                    moves.append((si, low.bit_length() - 1, s))
                    d ^= low
    return moves


def apply(bb, res, player, mv):
    """Play move `mv` for `player`, changing bb and res in place."""
    src, dst, s = mv
    k = (0 if player == 1 else 3) + s
    if src < 0:
        res[k] -= 1
    else:
        bb[k] &= ~(1 << src)
    bb[k] |= 1 << dst


def undo(bb, res, player, mv):
    """Take back move `mv` of `player` (the exact reverse of apply)."""
    src, dst, s = mv
    k = (0 if player == 1 else 3) + s
    bb[k] &= ~(1 << dst)
    if src < 0:
        res[k] += 1
    else:
        bb[k] |= 1 << src


def to_move(mv):
    """Convert (src, dest, size) to the referee's helpers.Move."""
    src, dst, s = mv
    return Move(None if src < 0 else divmod(src, 4), divmod(dst, 4), s)


PASS = None


def winning_move(bb, res, obs, player, lines, allow_moves):
    """A move that wins at once for `player`, or None.

    Only a line that already holds all but one of the player's top pieces can be completed in one
    move, so only the missing cell of such a line is tried.
    """
    top1, top2 = tops(bb)
    mine = top1 if player == 1 else top2
    s1, m1, l1, s2, m2, l2 = bb
    any_l = l1 | l2
    any_ml = m1 | m2 | any_l
    free = FULL & ~obs
    dest = (free & ~(s1 | s2 | any_ml), free & ~any_ml, free & ~any_l)
    k = 0 if player == 1 else 3
    for m in lines:
        gap = m & ~mine
        if gap & (gap - 1):
            continue
        x = gap.bit_length() - 1
        for s in (0, 1, 2):
            if res[k + s] and gap & dest[s]:
                return (-1, x, s)
        if allow_moves:
            own_top = (bb[k] & ~any_ml, bb[k + 1] & ~any_l, bb[k + 2])
            for s in (0, 1, 2):
                if not gap & dest[s]:
                    continue
                src = own_top[s]
                while src:
                    sb = src & -src
                    src ^= sb
                    mv = (sb.bit_length() - 1, x, s)
                    apply(bb, res, player, mv)
                    w = winner_after(bb, player, lines)
                    undo(bb, res, player, mv)
                    if w == player:
                        return mv
    return None


def nth_bit(mask, n):
    """Index of the n-th set bit of mask, counting from 0 at the lowest bit."""
    for _ in range(n):
        mask &= mask - 1
    return (mask & -mask).bit_length() - 1


def random_legal_move(bb, res, obs, player, allow_moves, rng):
    """A uniformly random legal move of `player`, or None if there is none.

    Same distribution as picking from gen_moves(), but faster: it counts the moves of each kind
    with bit counts and builds only the one it picks.
    """
    s1, m1, l1, s2, m2, l2 = bb
    any_l = l1 | l2
    any_ml = m1 | m2 | any_l
    free = FULL & ~obs
    dest = (free & ~(s1 | s2 | any_ml), free & ~any_ml, free & ~any_l)
    k = 0 if player == 1 else 3
    groups = []
    for s in (0, 1, 2):
        if res[k + s] and dest[s]:
            groups.append((dest[s].bit_count(), -1, s))
    if allow_moves:
        own_top = (bb[k] & ~any_ml, bb[k + 1] & ~any_l, bb[k + 2])
        for s in (0, 1, 2):
            if own_top[s] and dest[s]:
                groups.append((own_top[s].bit_count() * dest[s].bit_count(), own_top[s], s))
    total = sum(g[0] for g in groups)
    if not total:
        return None
    i = rng.randrange(total)
    for n, src, s in groups:
        if i < n:
            if src == -1:
                return (-1, nth_bit(dest[s], i), s)
            nd = dest[s].bit_count()
            return (nth_bit(src, i // nd), nth_bit(dest[s], i % nd), s)
        i -= n


class Node:
    """One position of the search tree, reached by `move` of player `mover`."""
    __slots__ = ("move", "mover", "parent", "children", "untried", "visits", "score", "result")

    def __init__(self, move, mover, parent, untried, result):
        self.move, self.mover, self.parent = move, mover, parent
        self.children = []
        self.untried = untried
        self.visits = 0
        self.score = 0.0
        self.result = result


@register_agent("student_agent")
class MCTSAgent(Agent):
    """Runs ITERATIONS rounds of select / expand / random rollout / backpropagate, then plays the
    most visited move. A move that wins at once is always played, and is always taken in rollouts."""

    def __init__(self, seed=None, iterations=ITERATIONS):
        super().__init__()
        self.name = "MCTSBaseline"
        if seed is None:
            seed = os.environ.get("BASELINE_SEED")
        self.rng = random.Random(None if seed is None else int(seed))
        self.iterations = iterations
        self.calls = 0

    def step(self, board, reserves, player, opponent):
        deadline = time.perf_counter() + TIME_CAP
        self.allow_moves = constants.ALLOW_MOVES
        bb, res, self.obs = from_arrays(board, reserves)
        self.lines = line_masks(constants.WIN_LENGTH, self.obs)
        ply = 2 * self.calls + player - 1 if self.allow_moves else 0
        self.calls += 1

        win = winning_move(bb, res, self.obs, player, self.lines, self.allow_moves)
        if win is not None:
            return to_move(win)
        root = Node(None, opponent, None, self.legal(bb, res, player), None)
        for i in range(self.iterations):
            if i & 63 == 0 and time.perf_counter() > deadline:
                break
            self.iterate(root, list(bb), list(res), player, ply)
        best = max(root.children, key=lambda ch: ch.visits)
        return to_move(best.move)

    def legal(self, bb, res, player):
        """Legal moves of `player`; [PASS] if board moves are off and the player cannot place."""
        moves = gen_moves(bb, res, self.obs, player, self.allow_moves)
        if not moves and not self.allow_moves and gen_moves(bb, res, self.obs, 3 - player, False):
            return [PASS]
        return moves

    def play(self, bb, res, player, mv, ply):
        """Play mv; return the result: None if the game goes on, else the winner (0 = draw)."""
        if mv is not PASS:
            apply(bb, res, player, mv)
            w = winner_after(bb, player, self.lines)
            if w:
                return w
        if ply + 1 >= constants.MAX_PLIES:
            return 0
        return None

    def no_move_result(self, player):
        return 3 - player if self.allow_moves else 0

    def iterate(self, root, bb, res, player, ply):
        node = root
        while not node.untried and node.children and node.result is None:
            log_n = math.log(node.visits)
            node = max(node.children,
                       key=lambda ch: ch.score / ch.visits + EXPLORATION * math.sqrt(log_n / ch.visits))
            self.play(bb, res, player, node.move, ply)
            player, ply = 3 - player, ply + 1
        result = node.result
        if result is None and node.untried:
            i = self.rng.randrange(len(node.untried))
            node.untried[i], node.untried[-1] = node.untried[-1], node.untried[i]
            mv = node.untried.pop()
            result = self.play(bb, res, player, mv, ply)
            player, ply = 3 - player, ply + 1
            untried = []
            if result is None:
                if winning_move(bb, res, self.obs, player, self.lines, self.allow_moves) is not None:
                    result = player
                else:
                    untried = self.legal(bb, res, player)
                    if not untried:
                        result = self.no_move_result(player)
            child = Node(mv, 3 - player, node, untried, result)
            node.children.append(child)
            node = child
        elif result is None:
            result = self.no_move_result(player)
            node.result = result
        while result is None:
            if winning_move(bb, res, self.obs, player, self.lines, self.allow_moves) is not None:
                result = player
                break
            mv = random_legal_move(bb, res, self.obs, player, self.allow_moves, self.rng)
            if mv is None:
                if self.allow_moves or not gen_moves(bb, res, self.obs, 3 - player, False):
                    result = self.no_move_result(player)
                    break
                mv = PASS
            result = self.play(bb, res, player, mv, ply)
            player, ply = 3 - player, ply + 1
        while node is not None:
            node.visits += 1
            if result == node.mover:
                node.score += 1.0
            elif result == 0:
                node.score += 0.5
            node = node.parent
