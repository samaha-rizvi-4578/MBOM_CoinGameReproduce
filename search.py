"""Classical search baseline for the Coin Game:  A* (and BFS, for verification).

    python search.py            # self-test: A* is optimal and complete on 3x3 / 5x5 / 7x7, compared with BFS; plus the scripted score

WHAT CLASSICAL SEARCH CAN DO HERE
  Classical search needs a problem it can simulate exactly: a state, a deterministic transition model, a goal test and a step cost.
  The agent's OWN movement on the wrapped N x N board is exactly such a problem, so A* finds the shortest path to the coin.
  What it cannot model is the other player (an unknown, possibly learning policy) and the random respawn of the coin, so it
  replans at every step (receding horizon) and treats the opponent as part of the unmodelled world.  That is the contrast with
  MBOM, which LEARNS a model of the opponent and of the environment instead of being given one.

THE AGENT (`AStarAgent`, blue = player 0)
  * coin has the agent's colour -> plan with A* from the agent's cell to the coin cell, execute the first action, replan next step
    (+1 for the team on collection).
  * coin has the other colour   -> do NOT collect it (collecting costs the team 2 - 1 = -1): take a safe move that does not land
    on the coin, preferring to undo the previous move so the agent stays near the same place and is ready for the next coin.
  It uses only the observation (positions are decoded from coordinates / N), needs no training and never learns.

NOTE (honest): the board has no obstacles, so the wrapped Manhattan distance is the EXACT cost-to-go.  The heuristic is therefore
perfect, A* expands only the nodes on an optimal path, and the baseline coincides with the scripted 'cooperative' policy of
env.py except for the safe-move rule.  The search itself is real (priority queue, closed set, admissible and consistent
heuristic) and is verified against BFS below; it simply has little to search in this game.
"""
import heapq
import itertools
import numpy as np
import torch
import config as C
from env import CoinGame, MOVES, BLUE, OBS_DIM, BLUE_POS, COIN_POS, COIN_COLOR, EPISODE_LEN

MOVE_LIST = [tuple(m) for m in MOVES]                    # up, down, left, right as (d_row, d_col)


# ----------------------------------------------------------------------------------------------------------------------
# the search problem
# ----------------------------------------------------------------------------------------------------------------------
def wrapped_dist(p, q, n):
    """Length of the shortest path between two cells of the wrapped n x n board (= wrapped Manhattan distance)."""
    dr, dc = abs(p[0] - q[0]) % n, abs(p[1] - q[1]) % n
    return min(dr, n - dr) + min(dc, n - dc)


def successors(p, n, blocked=frozenset()):
    """Deterministic transition model: (action, next cell) for the 4 moves, skipping blocked cells."""
    for a, (dr, dc) in enumerate(MOVE_LIST):
        q = ((p[0] + dr) % n, (p[1] + dc) % n)
        if q not in blocked:
            yield a, q


def astar(start, goals, n, blocked=frozenset()):
    """A* on the wrapped n x n board with unit step cost.  h(cell) = min over goal cells of the wrapped Manhattan distance, which
    is admissible (never overestimates) and consistent (one move changes it by at most 1).
    Returns (list of actions from start to the nearest goal, number of expanded nodes); (None, expanded) if no path exists."""
    goals = set(goals)
    h = lambda p: min(wrapped_dist(p, g, n) for g in goals)
    tie = itertools.count()                                              # deterministic tie-break: first in, first out
    open_ = [(h(start), next(tie), 0, start)]; g_cost, parent, closed, expanded = {start: 0}, {}, set(), 0
    while open_:
        _, _, g, cur = heapq.heappop(open_)
        if cur in closed:
            continue
        if cur in goals:                                                 # goal test on expansion
            path = []
            while cur != start:
                cur, a = parent[cur]; path.append(a)
            return path[::-1], expanded
        closed.add(cur); expanded += 1
        for a, nxt in successors(cur, n, blocked):
            ng = g + 1
            if ng < g_cost.get(nxt, 1e9):
                g_cost[nxt] = ng; parent[nxt] = (cur, a)
                heapq.heappush(open_, (ng + h(nxt), next(tie), ng, nxt))
    return None, expanded


def bfs(start, goals, n, blocked=frozenset()):
    """Uninformed breadth-first search (the reference for optimality; expands more nodes than A*)."""
    goals, frontier, seen, expanded = set(goals), [(start, [])], {start}, 0
    for cur, path in frontier:
        if cur in goals:
            return path, expanded
        expanded += 1
        for a, nxt in successors(cur, n, blocked):
            if nxt not in seen:
                seen.add(nxt); frontier.append((nxt, path + [a]))
    return None, expanded


# ----------------------------------------------------------------------------------------------------------------------
# the agent
# ----------------------------------------------------------------------------------------------------------------------
class AStarAgent:
    """Blue player driven by A* (see the module docstring).  Interface = PPOAgent.act(obs) -> (action, log-prob placeholder)."""
    def __init__(self, grid_size=None):
        self.grid_size = C.GRID_SIZE if grid_size is None else int(grid_size)
        self.prev, self.expanded, self.plans = {}, 0, 0

    def set_grid(self, n):
        self.grid_size = int(n)

    def _decode(self, o):
        n = self.grid_size
        cell = lambda sl: [tuple(int(v) for v in row) for row in torch.round(o[:, sl] * n).tolist()]
        return cell(BLUE_POS), cell(COIN_POS), o[:, COIN_COLOR].argmax(-1).tolist()

    @torch.no_grad()
    def act(self, o):
        n, acts = self.grid_size, []
        for b, (pos, coin, colour) in enumerate(zip(*self._decode(o))):
            if colour == BLUE:                                            # own colour: plan the shortest path with A*
                path, exp = astar(pos, {coin}, n); self.expanded += exp; self.plans += 1
                a = path[0] if path else 0
            else:                                                         # other colour: never step on it
                safe = [a for a, q in successors(pos, n, frozenset({coin}))]
                undo = self.prev.get(b, 0) ^ 1                            # opposite of the previous move (up<->down, left<->right)
                a = undo if undo in safe else (safe[0] if safe else 0)
            self.prev[b] = a; acts.append(a)
        return torch.tensor(acts), torch.zeros(len(acts))

    def probs(self, o):
        a, _ = self.act(o)
        return torch.nn.functional.one_hot(a, C.N_ACTIONS).float()

    def state_dict(self):                                                 # nothing is learned
        return {}

    def load_state_dict(self, s):
        pass


# ----------------------------------------------------------------------------------------------------------------------
# self-test
# ----------------------------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("A* vs BFS on every (start, goal) pair of the wrapped board:")
    for n in (3, 5, 7):
        cells = [(r, c) for r in range(n) for c in range(n)]; same = exp_a = exp_b = pairs = 0
        for s in cells:
            for g in cells:
                if s == g:
                    continue
                pa, ea = astar(s, {g}, n); pb, eb = bfs(s, {g}, n)
                same += (len(pa) == len(pb) == wrapped_dist(s, g, n)); exp_a += ea; exp_b += eb; pairs += 1
        print(f"  {n}x{n}: optimal (= BFS = wrapped Manhattan) in {same}/{pairs} pairs;  nodes expanded per search:  A* {exp_a / pairs:5.1f}   BFS {exp_b / pairs:5.1f}")
    print("\nScore of the A* agent (blue) with a scripted partner that also chases only ITS colour (team score per 150-step episode):")
    from env import _toward
    for n in (3, 5, 7):
        env = CoinGame(200, 0, n); o = torch.tensor(env.reset()); agent = AStarAgent(n); tot = np.zeros(200)
        for _ in range(EPISODE_LEN):
            a_b, _ = agent.act(o)
            a_r = np.where(env.coin_color == 1, _toward(env.p_red, env.coin, n), env.rng.randint(0, 4, 200))
            o, rb, rr, _, _ = env.step(a_b.numpy(), a_r); o = torch.tensor(o); tot += rb + rr
        print(f"  {n}x{n}: {tot.mean():6.1f} +- {tot.std():4.1f}   (A* expansions per plan: {agent.expanded / agent.plans:.1f})")