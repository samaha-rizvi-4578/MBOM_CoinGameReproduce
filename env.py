"""The Coin Game  [Supp, Appendix E, Fig. 10(c)], vectorised over `n_envs` independent games.

    +-----+-----+-----+     two players: BLUE (player 0, the MBOM agent) and RED (player 1, the partner)
    |  .  |  B  |  .  |     one coin at a time, blue or red, on a random cell
    +-----+-----+-----+     a player that steps on the coin collects it
    |  C  |  .  |  R  |
    +-----+-----+-----+     payoff table (blue / red) -- the six panels of Fig. 10(c):
    |  .  |  .  |  .  |        blue takes blue coin  +1 / 0        red takes red coin   0 / +1
    +-----+-----+-----+        blue takes red  coin  +1 / -2        red takes blue coin -2 / +1
                               nobody collects       0 / 0         both reach the coin: one of them gets it (A3)

In the cooperative task of Sec. 5.3 both agents are trained on the SUM r_blue + r_red.  Grabbing any coin ("greedy")
is worth +1 or -1 to the team depending on the colour, so greedy play scores ~0 in total; only collecting your OWN
colour is cooperative.  That is the social dilemma the game is built around.
"""
import numpy as np
from config import GRID_SIZE, EPISODE_LEN, N_ACTIONS, REWARD_COLLECT, PENALTY_WRONG_COLOR

G = GRID_SIZE                   # default board size (kept as a module constant for visualize.py); CoinGame(grid_size=N) overrides it
MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])          # up, down, left, right  (row, col), wrap-around
ACTION_NAMES = ["up", "down", "left", "right"]
BLUE, RED = 0, 1
# Observation: a FIXED-LENGTH vector of 14 numbers for ANY board size N (fully observed), all coordinates divided by N:
#   [0:2]  blue (x, y)/N       [2:4]  red (x, y)/N       [4:6]  coin (x, y)/N       [6:8]  coin colour one-hot ([1,0] blue, [0,1] red)
#   [8:10] (blue - coin)/N     [10:12] (red - coin)/N    [12:14] (blue - red)/N                (x = row, y = column)
# A small MLP therefore runs unchanged on 3 x 3, 5 x 5, 7 x 7 ... boards.
BLUE_POS, RED_POS, COIN_POS, COIN_COLOR, REL = slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8), slice(8, 14)
OBS_DIM = 14


def payoffs(blue_got, red_got, coin_color):
    """Fig. 10(c).  Arguments are arrays of bool (who collected the coin) and int (coin colour).  Returns (r_blue, r_red)."""
    r_blue = REWARD_COLLECT * blue_got + PENALTY_WRONG_COLOR * (red_got & (coin_color != RED))
    r_red = REWARD_COLLECT * red_got + PENALTY_WRONG_COLOR * (blue_got & (coin_color != BLUE))
    return r_blue.astype(np.float32), r_red.astype(np.float32)


class CoinGame:
    def __init__(self, n_envs=1, seed=0, grid_size=None):
        self.B, self.rng = n_envs, np.random.RandomState(seed)
        self.G = GRID_SIZE if grid_size is None else int(grid_size)          # board is G x G

    # ---- helpers -------------------------------------------------------------------------
    def _cell(self, p):
        return p[:, 0] * self.G + p[:, 1]

    def _spawn(self, mask):
        """A3/A2: (re)place the coin on a random cell that no player stands on, with a random colour."""
        G = self.G
        cell = self.rng.randint(0, G * G, self.B)
        for _ in range(4):
            bad = (cell == self._cell(self.p_blue)) | (cell == self._cell(self.p_red))
            cell = np.where(bad, (cell + self.rng.randint(1, G * G, self.B)) % (G * G), cell)
        self.coin = np.where(mask[:, None], np.stack([cell // G, cell % G], 1), self.coin)
        self.coin_color = np.where(mask, self.rng.randint(0, 2, self.B), self.coin_color)

    def reset(self):
        G = self.G
        c = np.stack([self.rng.permutation(G * G)[:2] for _ in range(self.B)])
        self.p_blue = np.stack([c[:, 0] // G, c[:, 0] % G], 1)
        self.p_red = np.stack([c[:, 1] // G, c[:, 1] % G], 1)
        self.coin, self.coin_color, self.t = np.zeros((self.B, 2), int), np.zeros(self.B, int), 0
        self._spawn(np.ones(self.B, bool))
        return self.observe()

    def observe(self):
        """Normalised-coordinate observation, 14 numbers whatever the board size (layout in the header of this file)."""
        n = float(self.G)
        b, r, c = self.p_blue / n, self.p_red / n, self.coin / n
        colour = np.eye(2)[self.coin_color]                                   # [1, 0] blue coin, [0, 1] red coin
        return np.concatenate([b, r, c, colour, b - c, r - c, b - r], 1).astype(np.float32)

    # ---- dynamics ------------------------------------------------------------------------
    def step(self, a_blue, a_red):
        """Both players move simultaneously.  Returns obs, r_blue, r_red, done, info."""
        self.p_blue = (self.p_blue + MOVES[a_blue]) % self.G
        self.p_red = (self.p_red + MOVES[a_red]) % self.G
        on_b, on_r = (self.p_blue == self.coin).all(1), (self.p_red == self.coin).all(1)
        both = on_b & on_r
        blue_wins_tie = self.rng.rand(self.B) < 0.5                         # A3
        got_b = (on_b & ~on_r) | (both & blue_wins_tie)
        got_r = (on_r & ~on_b) | (both & ~blue_wins_tie)
        r_b, r_r = payoffs(got_b, got_r, self.coin_color)
        info = dict(got_blue=got_b.copy(), got_red=got_r.copy(), coin_color=self.coin_color.copy())
        self._spawn(got_b | got_r)                                         # A2
        self.t += 1
        return self.observe(), r_b, r_r, self.t >= EPISODE_LEN, info

    def counterfactual_team_reward(self, a_blue):
        """What the TRUE environment would pay (team reward, expectation over the tie-break) for each of the 4 actions the
        red player could take instead, given blue plays a_blue.  Used only to visualise how good the learned model is."""
        pb = (self.p_blue + MOVES[a_blue]) % self.G
        on_b = (pb == self.coin).all(1)
        out = np.zeros((self.B, N_ACTIONS), np.float32)
        team = lambda gb, gr: sum(payoffs(gb, gr, self.coin_color))
        for c in range(N_ACTIONS):
            on_r = (((self.p_red + MOVES[c]) % self.G) == self.coin).all(1)
            both = on_b & on_r
            out[:, c] = np.where(both, 0.5 * team(on_b, np.zeros_like(on_b)) + 0.5 * team(np.zeros_like(on_r), on_r),
                                 team(on_b, on_r))
        return out


# ---- reference (non-learning) policies: used for the horizontal reference lines in the learning-curve figure ----------
def _toward(p, coin, G):
    """Shortest wrapped move towards the coin on a G x G board: rows first, then columns (0 up, 1 down, 2 left, 3 right)."""
    dr, dc = (coin[:, 0] - p[:, 0]) % G, (coin[:, 1] - p[:, 1]) % G
    return np.where(dr != 0, np.where(dr <= G - dr, 1, 0), np.where(dc != 0, np.where(dc <= G - dc, 3, 2), 0))


def reference_score(kind, n_envs=300, seed=0, grid_size=None):
    """kind: 'random' | 'greedy' (everybody chases the coin) | 'cooperative' (chase only a coin of your own colour)."""
    env = CoinGame(n_envs, seed, grid_size); env.reset(); total = np.zeros(n_envs)
    for _ in range(EPISODE_LEN):
        rnd = lambda: env.rng.randint(0, N_ACTIONS, n_envs)
        if kind == "random":
            a_b, a_r = rnd(), rnd()
        else:
            a_b, a_r = _toward(env.p_blue, env.coin, env.G), _toward(env.p_red, env.coin, env.G)
            if kind == "cooperative":
                a_b, a_r = np.where(env.coin_color == BLUE, a_b, rnd()), np.where(env.coin_color == RED, a_r, rnd())
        _, rb, rr, _, _ = env.step(a_b, a_r)
        total += rb + rr
    return float(total.mean()), float(total.std())


if __name__ == "__main__":
    print("Sanity check against the paper's statements (episode score = sum of both players' rewards):")
    for n in sorted({3, 5, 7, G}):
        print(f"  board {n} x {n}:")
        for k in ["random", "greedy", "cooperative"]:
            m, s = reference_score(k, grid_size=n)
            print(f"    {k:12s} {m:6.1f} +- {s:4.1f}")
    print("  (paper Sec. 5.3: greedy learners 'learn a greedy strategy ... which leads to a zero total score')")
