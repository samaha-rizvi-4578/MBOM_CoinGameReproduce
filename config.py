"""Every number used by the Coin Game reproduction, in one place, with where it comes from.

Sources
  [Paper]  Yu et al., "Model-Based Opponent Modeling", NeurIPS 2022 (main paper)
  [Supp]   the NeurIPS 2022 supplementary material (Appendix A-E, Table 4)
Anything the paper does NOT specify is listed in ASSUMED, so you can see exactly where this code had to choose.
"""

import math
import os

# ----------------------------------------------------------------------------------------------
# Coin Game rules                                     [Supp, Appendix E "Coin Game" + Fig. 10(c)]
# ----------------------------------------------------------------------------------------------
# Grid size N (N x N board).  The paper uses 3 x 3; 5 and 7 are generalisation settings (extension).  Change it here, with the
# environment variable MBOM_GRID_SIZE, or with `--grid-size N` on train.py / protocol.py (that flag sets the variable, so worker
# processes see it too).  Observations have a FIXED length for every N (see env.py), so one set of MLP weights fits all sizes.
GRID_SIZE = int(os.environ.get("MBOM_GRID_SIZE", 3))
GRID = GRID_SIZE            # backward-compatible alias
EPISODE_LEN = 150           # "The length of the game is 150 timesteps"
N_ACTIONS = 4               # up / down / left / right                                 (assumption A1)
REWARD_COLLECT = +1.0       # "If the player moves to the position of the coin, the player ... receives +1"
PENALTY_WRONG_COLOR = -2.0  # "if the color of the collected coin is different from the player's color,
                            #  the other player receives a reward of -2"

# ----------------------------------------------------------------------------------------------
# Hyper-parameters                                    [Supp, Table 4, column "Coin Game"]
# ----------------------------------------------------------------------------------------------
PPO = dict(
    hidden=(64, 32),        # policy / value hidden units: MLP[64,32], ReLU
    lr=1e-3,                # PPO learning rate 0.001 (Adam)
    n_updates=10,           # "num. of updates" 10
    gamma=0.0,              # value discount factor 0  (the Coin Game reward is immediate)
    gae_lambda=0.0,         # GAE parameter 0
    clip=0.115,             # clip parameter 0.115
)
PPO_LARGE_GRID = dict(      # EXTENSION (not in Table 4): on boards larger than 3 x 3 the coin can be several steps away, so a discount
    gamma=0.9, gae_lambda=0.9,  # of 0 gives the policy no signal to walk towards it, and the lookahead of Eq. (4) (k > 1) would be discounted
)                               # away.  N <= 3 keeps Table 4's gamma = lambda = 0 exactly.  Set both to 0.0 to force Table 4 everywhere.


def ppo_discount(n=None):
    """(gamma, GAE lambda) for an N x N board:  Table 4 for N <= 3, PPO_LARGE_GRID above."""
    n = GRID_SIZE if n is None else n
    return (PPO["gamma"], PPO["gae_lambda"]) if n <= 3 else (PPO_LARGE_GRID["gamma"], PPO_LARGE_GRID["gae_lambda"])


def rollout_horizon(n=None):
    """Distance-adaptive lookahead (extension):  k = max(k_config, ceil(N / 2)).  N = 3 -> 2, N = 5 -> 3, N = 7 -> 4.
    NOTE: with gamma = 0 (N = 3, Table 4) later imagined steps are multiplied by 0^j = 0, so k only matters when gamma > 0."""
    n = GRID_SIZE if n is None else n
    return max(IOP["rollout_horizon"], int(math.ceil(n / 2)))


OPPONENT_MODEL = dict(      # level-0 IOP, Eq. (3)
    hidden=(64, 32), lr=1e-3, batch_size=64, n_updates=10,
)
IOP = dict(                 # imagined opponent policies, Algorithm 1 / Eq. (4)-(8)
    n_levels=2,             # "num. of levels M" = 2 for the Coin Game
    lr=0.005,               # IOP learning rate 0.005
    n_updates=3,            # IOP "update times" 3
    rollout_horizon=1,      # "rollout horizon" k = 1
    psi_decay=0.9,          # "decayed factor of Psi" lambda = 0.9
    psi_horizon=10,         # "horizon of Psi" H = 10
    softmax_temperature=1.0,  # "s-softmax parameter" 1  (softer-softmax = softmax with temperature, Eq. 8)
)
RECIP = dict(               # Proactive / Reciprocal rollouts (extension, NOT in the paper): shaping of the IMAGINED return only
    enabled=False,          # default for MBOMAgent(); train.py --recip switches it on per run, so runs/ stays the paper baseline
    recip_beta=1.5,         # deterrence: subtracted when the opponent steals the agent's coin colour in the imagined step
    recip_eta=0.5,          # mutual colour adherence bonus
    eta_mode="trajectory",  # "trajectory": once, when BOTH players have collected their OWN colour inside the same rollout
                            # "step": at every imagined step in which the opponent collects its own colour and the agent does not steal
)
N_ITERATIONS = 200          # Fig. 4(b) x-axis: "iterations" 0..200

# ----------------------------------------------------------------------------------------------
# NOT specified in the paper -> my choices (documented, so they can be changed)
# ----------------------------------------------------------------------------------------------
ASSUMED = dict(
    A1_actions="4 moves, wrap-around grid (as in Lerer & Peysakhovich 2018 / LOLA's Coin Game)",
    A2_coin="exactly one coin on the board; random colour and random free cell; a new one appears as soon as it is collected",
    A3_tie_break="if both players step on the coin in the same step, one of them (random) collects it",
    A4_reward="both agents are trained on the TEAM reward r_blue + r_red (Sec. 5.3: 'maximize the sum of rewards')",
    A5_iteration="one iteration = one 150-step episode (the paper does not define 'iteration')",
    A6_ppo_extras="whole episode as one batch; entropy bonus 0.01; value-loss weight 0.5",
    A7_net_sizes="environment model and IOPs use MLP[64,32] (Table 4 gives sizes only for policy/value/opponent model)",
    A8_rollout_samples="Eq. (4) 'Unif' sequences: 4 random opponent-action sequences per candidate action",
    A9_value_bootstrap="Eq. (4) is used (no V^o bootstrap of Eq. 5); with gamma = 0 both are identical anyway",
    A10_partner="MBOM agent (blue) is paired with a co-learning PPO agent (red); the paper trains both with the same method, "
                "but its released trainer.py also pairs MBOM with a PPO opponent",
    A11_replay="replay buffer for the environment model / level-0 IOP keeps the last 6000 real transitions",
    A12_k_irrelevant="because gamma = 0, Eq. (4)'s value is only the immediate reward, so the rollout horizon k has no effect here",
    A13_observation="EXTENSION: grid-size independent 14-number observation: positions / N of both players and the coin, the coin colour "
                    "one-hot, and the three difference vectors (blue-coin, red-coin, blue-red) / N (the paper does not specify its encoding)",
    A14_large_grid_discount="EXTENSION: gamma = lambda = 0.9 when N > 3 (config.PPO_LARGE_GRID); Table 4's 0 is kept for N = 3",
    A15_adaptive_horizon="EXTENSION: k = max(1, ceil(N / 2)) (config.rollout_horizon), so N = 3 uses k = 2 instead of Table 4's 1",
)
N_ROLLOUT_SEQUENCES = 4
REPLAY_CAPACITY = 6000
ENTROPY_COEF = 0.01
USE_VALUE_BOOTSTRAP = False
MAX_LEVELS = 3              # levels kept in memory so that the "M = 3" ablation (Appendix C) can be evaluated too

# ----------------------------------------------------------------------------------------------
# Evaluation modes = the paper's ablations                              [Paper Sec. 5.3-5.4, Fig. 3, Table 2, Appendix C]
#   name : (IOP levels used, which IOP set, how they are mixed, what it is in the paper)
# ----------------------------------------------------------------------------------------------
MODES = {
    "mbom":    ([0, 1],    "br", "bayes",   "MBOM (M = 2 as in Table 4): level-0 + level-1 IOP, Bayesian mixing"),
    "mbom_M3": ([0, 1, 2], "br", "bayes",   "MBOM with M = 3 levels (Appendix C: effect of M)"),
    "l0":      ([0],       "br", "bayes",   "MBOM w/o IOPs: only the finetuned level-0 opponent model (Fig. 3a,b; Table 2)"),
    "phi1":    ([1],       "br", "bayes",   "MBOM-phi_1: the level-1 IOP alone, no mixing (Fig. 3c,d)"),
    "unif":    ([0, 1],    "br", "uniform", "MBOM-unif: IOPs mixed uniformly instead of Bayesian (Fig. 3c,d)"),
    "bm":      ([0, 1],    "bm", "bayes",   "MBOM-BM: IOPs finetuned on RANDOM actions instead of imagined best responses (Fig. 3a,b)"),
    "pro":     (None,      None, None,      "MBOM-pro: the policy is fed the TRUE opponent action (Table 2: 100% accurate opponent model)"),
}
