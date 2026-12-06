"""Visualizer for the Coin Game reproduction of "Model-Based Opponent Modeling" (Yu et al., NeurIPS 2022).

    python visualize.py play                       # animated dashboard: the game + everything MBOM is thinking (live window)
    python visualize.py play --save play.gif       # same, saved as a GIF   (--steps 60 --mode mbom --seed 0 --episode-seed 3)
    python visualize.py play --frame 20 --png f.png --no-show     # one still frame
    python visualize.py curves                     # Fig. 4(b)  analogue: learning curves PPO vs MBOM
    python visualize.py ablation                   # Fig. 3 / Table 2 / Appendix C analogues: opponent-model ablations
    python visualize.py alpha                      # Appendix B / Fig. 5-6 analogue: mixing weights alpha
    python visualize.py theory                     # Theorem 2: Bayesian posterior converges to the true opponent level
    python visualize.py envmodel                   # Eq. (2): how good is the learned environment model Gamma
    python visualize.py all                        # everything above -> figures/

Other board sizes (the observation has the same length for every N, so the same weights run anywhere):
    python visualize.py play --grid-size 5                          # agents trained on 3x3 playing 5x5, zero-shot (no retraining)
    python visualize.py play --grid-size 5 --runs runs_n5           # agents trained on 5x5 (python train.py --grid-size 5 --out runs_n5)

Run `python train.py` first (it creates runs/).  Mapping paper <-> code: see README.md.
"""
import argparse, glob, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("view", choices=["play", "curves", "ablation", "alpha", "theory", "envmodel", "all"])
ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="figures")
ap.add_argument("--seed", type=int, default=0, help="which trained run to look inside (play / alpha / theory / envmodel)")
ap.add_argument("--mode", default="mbom", help="which execution mode to watch: mbom l0 unif phi1 bm mbom_M3 pro (see config.MODES)")
ap.add_argument("--episode-seed", type=int, default=3); ap.add_argument("--steps", type=int, default=40, help="steps shown by `play`")
ap.add_argument("--save", default="", help="play: write a .gif"); ap.add_argument("--frame", type=int, default=-1)
ap.add_argument("--png", default="", help="play: write one still frame (use with --frame)")
ap.add_argument("--no-show", action="store_true")
ap.add_argument("--grid-size", type=int, default=None, help="board size N to draw / play on (default: config.GRID_SIZE = 3)")
ap.add_argument("--trained-on", type=int, default=None, help="board size the loaded weights were trained on (only used for the title; default: = --grid-size)")
args = ap.parse_args()
if args.grid_size:                                              # must be set before `import config` / `from env import G`
    os.environ["MBOM_GRID_SIZE"] = str(args.grid_size)
if args.no_show or args.view not in ("play",) or args.save or args.png:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.gridspec import GridSpec
import config as C
from env import ACTION_NAMES, G, reference_score
from agents import MBOMAgent, PPOAgent, BayesianMixer
from train import evaluate_mbom, env_model_samples

# ---- visual language ------------------------------------------------------------------------------------------------
INK, MUTED, GRID = "#191919", "#666666", "#ececec"
PPO_C, MBOM_C = "#257de0", "#f47230"                      # the two methods in every chart
BLUE_P, RED_P, GOLD = "#2b7de0", "#e8453c", "#f2b705"      # the two PLAYERS and the coin outline (semantic, as in Fig. 10c)
LEVEL_C = ["#9dc8f7", "#519ced", "#1b64be"]               # IOP levels 0,1,2 (one hue, light -> dark)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
SHORT = {"mbom": "MBOM\n(M=2)", "mbom_M3": "MBOM\nM=3", "l0": "w/o IOPs\n(level-0)", "phi1": "MBOM-φ1\n(one level)", "unif": "MBOM-\nunif",
         "bm": "MBOM-BM\n(random\nfinetune)", "pro": "MBOM-pro\n(true a_opp)"}


def clean(ax, grid=True):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def ci95(a):
    a = np.asarray(a); n = len(a)
    from scipy import stats
    return a.mean(0), (stats.t.ppf(0.975, n - 1) * a.std(0, ddof=1) / np.sqrt(n) if n > 1 else 0 * a.mean(0))


def load_logs():
    L = {"mbom": [], "ppo": []}
    for k in L:
        for f in sorted(glob.glob(f"{args.runs}/seed*/{k}.json")):
            L[k].append(json.load(open(f)))
    if not L["mbom"]:
        sys.exit(f"No runs found in '{args.runs}/'.  Run:  python train.py")
    return L


def load_agents(seed):
    ck = torch.load(f"{args.runs}/seed{seed}/mbom.pt")
    mb, partner = MBOMAgent(), PPOAgent()
    mb.load_state_dict(ck["mbom"]); partner.load_state_dict(ck["partner"])
    return mb, partner


def save(fig, name):
    os.makedirs(args.out, exist_ok=True)
    p = f"{args.out}/{name}"; fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig); print("wrote", p)


# =====================================================================================================================
# Fig. 4(b) analogue
# =====================================================================================================================
def fig_curves(L):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    it = np.array(L["mbom"][0]["iters"])
    a = ax[0]
    for kind, key, col, name, mk in [("ppo", "ppo", PPO_C, "PPO + PPO", "o"), ("mbom", "mbom", MBOM_C, "MBOM + PPO", "s")]:
        m, h = ci95([l["eval"][key]["score"] for l in L[kind]])
        a.fill_between(it, m - h, m + h, color=col, alpha=0.15, lw=0)
        a.plot(it, m, color=col, lw=2, marker=mk, ms=4, mec="white", mew=0.8)
        a.text(it[-1] + 3, m[-1] + (2 if kind == "ppo" else -8), f"{name}\n{m[-1]:.1f} at iteration {it[-1]}", color=INK, va="center", fontsize=8.5)
    zero = np.mean([reference_score("random")[0], reference_score("greedy")[0]])
    coop = reference_score("cooperative")[0]
    ast = [l["astar_score"] for l in L["ppo"] if "astar_score" in l]
    if ast:                                                    # classical-search baseline (search.py), no learning
        a.axhline(np.mean(ast), color=INK, ls="--", lw=1.2); a.text(it[-1] * 0.02, np.mean(ast) + 1.8, f"A* classical search (no learning) = {np.mean(ast):.1f}", color=INK, fontsize=8)
    a.axhline(zero, color=MUTED, ls=":", lw=1); a.text(it[-1] * 0.5, zero + 1.8, "random / greedy play ≈ 0  (the dilemma)", color=MUTED, fontsize=8)
    a.axhline(coop, color=MUTED, ls=":", lw=1); a.text(it[-1] * 0.02, coop + 2.2, "hand-coded cooperative policy ≈ %.0f" % coop, color=MUTED, fontsize=8)
    a.set_xlim(0, it[-1] * 1.35); a.set_xlabel("training iteration (1 episode of 150 steps each)"); a.set_ylabel("team score per episode (r_blue + r_red)")
    a.set_title(f"Fig. 4(b) analogue: deployed score, mean ± 95% CI ({len(L['mbom'])} seeds)"); clean(a)
    b = ax[1]
    for kind, col, name in [("ppo", PPO_C, "PPO + PPO"), ("mbom", MBOM_C, "MBOM + PPO (true a_opp as input)")]:
        tr = np.array([np.convolve(l["train_score"], np.ones(10) / 10, mode="valid") for l in L[kind]])
        m, h = ci95(tr); x = np.arange(len(m)) + 10
        b.fill_between(x, m - h, m + h, color=col, alpha=0.15, lw=0); b.plot(x, m, color=col, lw=2, label=name)
    b.set_xlabel("training iteration"); b.set_ylabel("score of the training episodes (10-iteration average)")
    b.set_title("Score during training (MBOM's rollouts use the TRUE partner action)"); clean(b); b.legend(frameon=False, loc="upper left")
    fig.text(0.01, -0.03, "Paper Fig. 4(b): PPO and MBOM both learn to cooperate (MBOM slightly higher); LOLA-DiCE / Meta-PG / Meta-MAPG stay ≈ 0 (not implemented here). "
             "Absolute scale differs from the paper's (~15) because the coin spawn rule is not specified.", fontsize=7.5, color=MUTED)
    save(fig, "fig_curves.png")


# =====================================================================================================================
# Fig. 3 / Table 2 / Appendix C analogue
# =====================================================================================================================
def fig_ablation(L):
    modes = ["l0", "phi1", "unif", "bm", "mbom", "mbom_M3", "pro"]
    last = lambda l, m, k: float(np.mean(l["eval"][m][k][-3:]))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    n = len(L["mbom"])
    for a, key, title, ylab in [(ax[0], "score", "Performance (Fig. 3 / Table 2 'Performance')", "final team score (mean of last 3 evaluations)"),
                                (ax[1], "kl", "Opponent-model error (Table 2 'Error', lower = better)", "KL( partner's true policy ‖ prediction )")]:
        for i, m in enumerate(modes):
            v = np.array([last(l, m, key) for l in L["mbom"]])
            if key == "kl" and m == "pro":
                v = np.zeros(n)
            a.bar(i, v.mean(), color=MBOM_C if m == "mbom" else "#d9d9d9", width=0.62, zorder=1)
            a.scatter(i + np.random.RandomState(i).uniform(-.12, .12, n), v, color=MBOM_C if m == "mbom" else MUTED, s=16, zorder=3, ec="white", lw=.6)
        if key == "score":
            p = np.array([last(l, "ppo", "score") for l in L["ppo"]]); a.axhline(p.mean(), color=PPO_C, lw=2)
            a.text(-0.45, p.mean(), "PPO + PPO", color=PPO_C, va="bottom", fontsize=8.5, weight="bold")
        a.set_xticks(range(len(modes))); a.set_xticklabels([SHORT[m] for m in modes], fontsize=7.5)
        a.set_ylabel(ylab, fontsize=8.5); a.set_title(title); clean(a)
    c = ax[2]
    for m in modes:
        s = np.array([last(l, m, "score") for l in L["mbom"]]); k = np.zeros(n) if m == "pro" else np.array([last(l, m, "kl") for l in L["mbom"]])
        c.scatter(k, s, s=22, color=MBOM_C if m == "mbom" else MUTED, alpha=0.8, ec="white", lw=.6)
        if m in ("l0", "mbom", "pro"):
            c.scatter([k.mean()], [s.mean()], s=70, marker="D", color=MBOM_C if m == "mbom" else INK, ec="white", zorder=4)
            c.annotate({"l0": "w/o IOPs", "mbom": "MBOM", "pro": "MBOM-pro"}[m] + " (mean)", (k.mean(), s.mean()), fontsize=7.5, color=INK, xytext=(6, -12 if m == "l0" else 6), textcoords="offset points")
    c.set_xlabel("opponent-model error (KL)"); c.set_ylabel("final team score"); c.set_title("Sec. 5.4: accuracy vs performance"); clean(c)
    fig.text(0.01, -0.07, "Same trained agent evaluated under each opponent model; one dot per seed.  Paper (Table 2, Triangle Game / One-on-One): error falls and performance rises from "
             "w/o IOPs → MBOM → MBOM-pro.  In the Coin Game the best move depends only on the visible state, so the opponent model has little to add.", fontsize=7.5, color=MUTED)
    save(fig, "fig_ablation.png")


# =====================================================================================================================
# Appendix B analogue
# =====================================================================================================================
def fig_alpha(L):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    it = np.array(L["mbom"][0]["iters"])
    al = np.array([l["alpha_mean"] for l in L["mbom"]])                      # (seeds, evals, levels)
    for m in range(al.shape[2]):
        mu, h = ci95(al[:, :, m]); ax[0].fill_between(it, mu - h, mu + h, color=LEVEL_C[m + 1] if m else LEVEL_C[0], alpha=0.25, lw=0)
        ax[0].plot(it, mu, color=LEVEL_C[m + 1] if m else LEVEL_C[0], lw=2); ax[0].text(it[-1] + 2, mu[-1], f"α{m} (level {m})", va="center", fontsize=8.5)
    ax[0].set_xlim(0, it[-1] * 1.25); ax[0].set_ylim(0, 1); ax[0].set_xlabel("training iteration"); ax[0].set_ylabel("mean mixing weight α_m")
    ax[0].set_title("How the Bayesian mixer weighs the IOPs during adaptation"); clean(ax[0])
    mb, partner = load_agents(args.seed)
    fr = evaluate_mbom(mb, partner, "mbom", n_episodes=1, seed=args.episode_seed, record=True)["frames"]
    t = np.arange(len(fr)); al = np.array([f["alpha"] for f in fr]); po = np.array([f["posterior"] for f in fr])
    for m in range(al.shape[1]):
        ax[1].plot(t, po[:, m], color=LEVEL_C[m + 1] if m else LEVEL_C[0], lw=0.8, alpha=0.5)
        ax[1].plot(t, al[:, m], color=LEVEL_C[m + 1] if m else LEVEL_C[0], lw=2, label=f"α{m}")
    ax[1].set_ylim(0, 1); ax[1].set_xlabel("step inside one 150-step episode"); ax[1].set_ylabel("weight")
    ax[1].set_title("One episode: α_m (thick, Eq. 8) and p(m | a_opp) (thin, Eq. 7)"); clean(ax[1]); ax[1].legend(frameon=True, framealpha=0.95, edgecolor="white", ncol=2, loc="center")
    fig.text(0.01, -0.07, "Paper Appendix B / Fig. 5-6: α moves differently against each opponent.  Here the partner is a slowly changing PPO learner, so the level-1 IOP "
             "(the imagined best response) rarely explains its actions better than the finetuned level-0 model.", fontsize=7.5, color=MUTED)
    save(fig, "fig_alpha.png")


# =====================================================================================================================
# Theorem 2 demonstration
# =====================================================================================================================
@torch.no_grad()
def fig_theory():
    """Theorem 2: P(m | a_0..a_t) -> P_true(m) as t grows.  Draw an opponent whose actions really come from IOP m*, run the paper's
    Bayes rule on it, and watch the posterior concentrate on m*.  Uses the trained level-0 / level-1 IOPs of the chosen run."""
    mb, _ = load_agents(args.seed)
    from env import CoinGame
    B, T = 300, 150
    env = CoinGame(B, 7); o = torch.tensor(env.reset())
    states = []
    for _ in range(T):
        states.append(o); o = torch.tensor(env.step(env.rng.randint(0, 4, B), env.rng.randint(0, 4, B))[0])
    probs = [torch.stack([F.softmax(mb.iops[m](s), -1) for m in (0, 1)], 1) for s in states]        # (B, 2, 4) per step
    kl01 = np.mean([(p[:, 0] * (torch.log(p[:, 0] + 1e-8) - torch.log(p[:, 1] + 1e-8))).sum(1).mean().item() for p in probs])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for a, true_m in zip(ax, (0, 1)):
        logpost = torch.zeros(B, 2); mix = BayesianMixer(2, B, "bayes"); seq, alpha = [], []
        for p in probs:
            at = torch.distributions.Categorical(probs=p[:, true_m]).sample()                       # the opponent IS level true_m
            logpost += torch.log(p[torch.arange(B), :, at] + 1e-8)                                  # Eq. (7) with a fixed uniform prior
            seq.append(F.softmax(logpost, -1)[:, true_m].numpy()); mix.update(p, at); alpha.append(mix.alpha()[:, true_m].numpy())
        seq, alpha = np.array(seq), np.array(alpha); x = np.arange(1, T + 1)
        a.fill_between(x, np.percentile(seq, 25, 1), np.percentile(seq, 75, 1), color=MBOM_C, alpha=0.2, lw=0)
        a.plot(x, np.median(seq, 1), color=MBOM_C, lw=2, label="posterior P(true level | a_0..a_t)  (Theorem 2)")
        a.plot(x, np.median(alpha, 1), color=INK, lw=1.6, ls="--", label="mixer weight α_true actually used (windowed Ψ, Eq. 8)")
        a.axhline(0.5, color=MUTED, lw=0.8, ls=":"); a.set_ylim(0, 1.02)
        a.set_title(f"true opponent = level-{true_m} IOP"); a.set_xlabel("observed opponent actions t"); clean(a)
    ax[0].set_ylabel("probability assigned to the true level"); ax[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.text(0.01, -0.07, f"Median and inter-quartile range over {B} simulated opponents.  The more the two IOPs differ (here KL(level-0‖level-1) = {kl01:.3f} nats per action), the faster the "
             "posterior concentrates; the windowed mixer α is deliberately less extreme so it can follow an opponent that keeps changing.", fontsize=7.5, color=MUTED)
    save(fig, "fig_theory_theorem2.png")


# =====================================================================================================================
# Eq. (2): environment model quality
# =====================================================================================================================
def fig_envmodel(L):
    mb, partner = load_agents(args.seed)
    d = env_model_samples(mb, partner)                                        # on the distribution Gamma is trained on / used on
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    for i, v in enumerate([-1.0, 0.0, 1.0]):
        sel = d["r_hat"][np.isclose(d["r_true"], v)]
        ax[0].scatter(i + np.random.RandomState(i).uniform(-.25, .25, len(sel)), sel, s=6, color=MBOM_C, alpha=0.35, lw=0)
        ax[0].hlines(v, i - .35, i + .35, color=INK, lw=2)
        ax[0].text(i, 1.45, f"n={len(sel)}", ha="center", fontsize=7.5, color=MUTED)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["true −1\n(wrong-colour coin)", "true 0\n(nothing)", "true +1\n(own-colour coin)"], fontsize=8)
    ax[0].set_ylabel("Γ's predicted team reward"); ax[0].set_title(f"Reward head of Γ, on-policy (seed {args.seed}; black = truth)"); ax[0].set_ylim(-1.8, 1.7); clean(ax[0])
    dg = [l["env_model"] for l in L["mbom"]]
    names = ["blue next cell", "red next cell", "coin cell\n(if not collected)"]; keys = ["blue_next_cell_acc", "red_next_cell_acc", "coin_cell_acc_if_kept"]
    for i, k in enumerate(keys):
        v = [x["on_policy"][k] for x in dg]; ax[1].bar(i, np.mean(v), color="#d9d9d9", width=0.6); ax[1].scatter([i] * len(v), v, color=MUTED, s=14, zorder=3, ec="white", lw=.6)
    ax[1].axhline(1 / 9, color=MUTED, ls=":", lw=1); ax[1].text(2.45, 1 / 9 + .02, "chance", ha="right", fontsize=7.5, color=MUTED)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(names, fontsize=8); ax[1].set_ylim(0, 1.05); ax[1].set_ylabel("exact one-step accuracy")
    ax[1].set_title("State head of Γ (one-hot cells), all seeds"); clean(ax[1])
    bars = [("constant\npredictor", [x["on_policy"]["reward_mae_baseline"] for x in dg], "#d9d9d9"), ("learned Γ\non-policy", [x["on_policy"]["reward_mae"] for x in dg], MBOM_C),
            ("learned Γ\nrandom play", [x["random_play"]["reward_mae"] for x in dg], "#f7b99a")]
    for i, (n, v, c) in enumerate(bars):
        ax[2].bar(i, np.mean(v), color=c, width=0.6); ax[2].scatter([i] * len(v), v, color=INK, s=12, zorder=3, ec="white", lw=.6)
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels([b[0] for b in bars], fontsize=8); ax[2].set_ylabel("reward MAE"); ax[2].set_title("Reward error vs a constant predictor"); clean(ax[2])
    fig.text(0.01, -0.07, "Γ is trained on real transitions by Eq. (2).  The coin respawn is random, so the next coin cell is only scored when no coin was collected.  Rewards are rare "
             "(a coin is collected only a few times per episode), which makes the reward head hard to learn from ~10 small updates per iteration; the paper does not report Γ's accuracy.  "
             "Only Γ's reward is used by MBOM here (gamma = 0, rollout horizon 1).", fontsize=7.5, color=MUTED, wrap=True)
    save(fig, "fig_env_model.png")


# =====================================================================================================================
# the animated dashboard
# =====================================================================================================================
def cell_xy(p):
    return p[1] + 0.5, (G - 1 - p[0]) + 0.5


ARROW = {0: (0, .32), 1: (0, -.32), 2: (-.32, 0), 3: (.32, 0)}


def draw_frame(axs, fr, k, hist):
    ab, ao, am, ae, at = axs
    for a in axs:
        a.clear()
    f = fr[k]; coin_name = ["blue", "red"][f["coin_color"]]
    # --- board -----------------------------------------------------------------------------------------------------
    ab.set_xlim(0, G); ab.set_ylim(0, G); ab.set_aspect("equal"); ab.set_xticks([]); ab.set_yticks([])
    for i in range(G + 1):
        ab.axhline(i, color="#bbb", lw=1); ab.axvline(i, color="#bbb", lw=1)
    cx, cy = cell_xy(f["coin"])
    ab.add_patch(plt.Circle((cx, cy), 0.2, fc=BLUE_P if f["coin_color"] == 0 else RED_P, ec=GOLD, lw=3, zorder=2))
    ab.text(cx, cy - 0.34, f"{coin_name} coin", ha="center", fontsize=7.5, color=INK)
    same = (f["p_blue"] == f["p_red"]).all()
    for who, p, col, a_ in (("B", f["p_blue"], BLUE_P, f["a_blue"]), ("R", f["p_red"], RED_P, f["a_red"])):
        x, y = cell_xy(p); x += (-.16 if who == "B" else .16) if same else 0
        ab.add_patch(plt.Circle((x, y), 0.2, fc=col, ec="white", lw=2, zorder=4)); ab.text(x, y, who, color="white", ha="center", va="center", weight="bold", zorder=5)
        dx, dy = ARROW[a_]; ab.annotate("", xy=(x + dx * 1.15, y + dy * 1.15), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=2), zorder=3)
    team = f["r_blue"] + f["r_red"]; cum = sum(g["r_blue"] + g["r_red"] for g in fr[:k + 1])
    if f["got_blue"] or f["got_red"]:
        who = "BLUE" if f["got_blue"] else "RED"
        ev = f"{who} collected the {coin_name} coin:  blue {f['r_blue']:+.0f}, red {f['r_red']:+.0f}  → team {team:+.0f}"
        evc = "#1a8a2a" if team > 0 else "#c0392b"
    else:
        ev, evc = "no coin collected this step", MUTED
    ab.set_title(f"The game (Fig. 10c)   step {f['t'] + 1}/{C.EPISODE_LEN}   team score {cum:+.0f}")
    ab.text(G / 2, -0.12, ev, ha="center", va="top", fontsize=8.5, color=evc, weight="bold")
    ab.text(G / 2, -0.42, f"positions at step start; arrows = chosen moves\n(blue/MBOM: {ACTION_NAMES[f['a_blue']]}, red/PPO: {ACTION_NAMES[f['a_red']]}); green line = outcome", ha="center", va="top", fontsize=7.5, color=MUTED)
    # --- opponent models ---------------------------------------------------------------------------------------------
    ao.set_title("Opponent models  π̃_m(a_opp | s)  and their mixture   [Eq. 3, 6]")
    if f["iop_probs"] is not None:
        series = [(f"level-{m} IOP", f["iop_probs"][i], LEVEL_C[min(m, 2)]) for i, m in enumerate(f["levels"])]
        series += [("mixture π_mix", f["q"], MBOM_C), ("true partner policy", f["true_probs"], None)]
    else:
        series = [("true partner action (pro)", f["q"], MBOM_C), ("true partner policy", f["true_probs"], None)]
    w = 0.8 / len(series)
    for j, (name, p, col) in enumerate(series):
        x = np.arange(4) - 0.4 + w * (j + 0.5)
        if col is None:
            ao.bar(x, p, width=w, fc="none", ec=INK, lw=1.2, label=name)
        else:
            ao.bar(x, p, width=w, color=col, label=name)
    ao.set_xticks(range(4)); ao.set_xticklabels(ACTION_NAMES); ao.set_ylim(0, 1.18); ao.set_ylabel("probability")
    ao.plot(f["a_red"], 1.08, marker="*", color=RED_P, ms=12, ls="", label="partner's real action")
    ao.plot(f["predicted"], 1.08, marker="v", color=INK, ms=7, ls="", mfc="none", label="sample fed to policy")
    ao.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12)); clean(ao)
    # --- Bayesian mixing ---------------------------------------------------------------------------------------------
    am.set_title("Bayesian mixing   α (Eq. 8)  and  p(m | a_opp) (Eq. 7)")
    if f["alpha"] is not None:
        L_ = len(f["alpha"]); xs = np.arange(L_)
        am.bar(xs - 0.2, f["alpha"], width=0.38, color=[LEVEL_C[min(m, 2)] for m in f["levels"]], label="α  (weight used now)")
        am.bar(xs + 0.2, f["posterior"], width=0.38, color=[LEVEL_C[min(m, 2)] for m in f["levels"]], alpha=0.45, hatch="//", ec="white", label="p(m|a_opp) after this step")
        am.set_xticks(xs); am.set_xticklabels([f"level {m}" for m in f["levels"]]); am.set_ylim(0, 1); am.legend(frameon=False, fontsize=7)
    else:
        am.text(0.5, 0.5, "mode 'pro': the policy is\ngiven the TRUE partner action,\nno mixing needed", ha="center", va="center", transform=am.transAxes, color=MUTED)
    clean(am)
    # --- environment model ----------------------------------------------------------------------------------------------
    ae.set_title("Environment model Γ vs the real game   [Eq. 2, 4]:  team reward if the PARTNER played action b (blue plays its chosen move)")
    x = np.arange(4)
    ae.bar(x - 0.2, f["true_reward"], width=0.38, color="#bdbdbd", label="real game")
    ae.bar(x + 0.2, f["model_reward"], width=0.38, color=MBOM_C, label="learned Γ")
    ae.plot(x, f["values"], ls="", marker="D", color=INK, ms=6, label="rollout value (Eq. 4), level-0 view")
    br = int(np.argmax(f["values"])); ae.plot(br, 1.55, marker="v", color=INK, ms=8, ls=""); ae.text(br + 0.1, 1.72, "imagined best response a_opp* (argmax of Eq. 4)", ha="left", fontsize=7.5)
    ae.axvspan(f["a_red"] - 0.45, f["a_red"] + 0.45, color=RED_P, alpha=0.08)
    ae.set_xticks(x); ae.set_xticklabels([f"b = {n}" + ("  (actual)" if i == f["a_red"] else "") for i, n in enumerate(ACTION_NAMES)])
    ae.axhline(0, color="#999", lw=0.8); ae.set_ylim(-1.7, 2.0); ae.legend(frameon=False, fontsize=7, ncol=3, loc="lower center"); clean(ae)
    # --- timeline -------------------------------------------------------------------------------------------------------
    t = np.arange(len(fr)); at.axvline(k, color=MUTED, lw=1)
    at.plot(t, hist["acc"], color=MBOM_C, lw=2, label="top-1 accuracy of the mixed prediction (10-step average)")
    if hist["alpha"] is not None:
        for m in range(hist["alpha"].shape[1]):
            at.plot(t, hist["alpha"][:, m], color=LEVEL_C[min(f["levels"][m], 2)], lw=1.6, label=f"α level {f['levels'][m]}")
    at.set_xlim(0, len(fr)); at.set_ylim(0, 1.3); at.set_xlabel("step"); at.set_title("Is MBOM predicting the partner, and which opponent model does it trust?")
    at.legend(frameon=False, fontsize=7, ncol=3, loc="upper right"); clean(at)


def make_play():
    mb, partner = load_agents(args.seed)
    fr = evaluate_mbom(mb, partner, args.mode, n_episodes=1, seed=args.episode_seed, record=True)["frames"][:args.steps]
    hit = np.array([float(np.argmax(f["q"]) == f["a_red"]) for f in fr])
    acc = np.array([hit[max(0, i - 9):i + 1].mean() for i in range(len(fr))])
    alpha = np.array([f["alpha"] for f in fr]) if fr[0]["alpha"] is not None else None
    hist = dict(acc=acc, alpha=alpha)
    fig = plt.figure(figsize=(15, 8.2))
    gs = GridSpec(3, 3, figure=fig, width_ratios=[1.0, 1.15, 0.85], height_ratios=[1.0, 0.95, 0.62], hspace=0.62, wspace=0.28)
    axs = (fig.add_subplot(gs[0:2, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[2, :]))
    board = f"{G}x{G} board" + (f" (zero-shot: trained on {args.trained_on}x{args.trained_on})" if args.trained_on and args.trained_on != G else "")
    fig.suptitle(f"Coin Game · MBOM (blue) with a PPO partner (red) · {board} · execution mode '{args.mode}': {C.MODES[args.mode][3]}", fontsize=10.5, x=0.01, ha="left")
    if args.png:
        draw_frame(axs, fr, args.frame if args.frame >= 0 else 0, hist)
        os.makedirs(os.path.dirname(args.png) or ".", exist_ok=True); fig.savefig(args.png, dpi=110, bbox_inches="tight"); print("wrote", args.png); return
    ani = animation.FuncAnimation(fig, lambda k: draw_frame(axs, fr, k, hist), frames=len(fr), interval=450, repeat=True)
    if args.save:
        ani.save(args.save, writer=animation.PillowWriter(fps=3), dpi=60); print("wrote", args.save)
    if not args.no_show and not args.save:
        fig.canvas.mpl_connect("key_press_event", lambda e: (ani.pause() if getattr(ani, "_paused", False) is False else ani.resume(), setattr(ani, "_paused", not getattr(ani, "_paused", False))) if e.key == " " else None)
        plt.show()


if __name__ == "__main__":
    v = args.view
    if v in ("curves", "ablation", "alpha", "envmodel", "all"):
        L = load_logs()
    if v in ("curves", "all"): fig_curves(L)
    if v in ("ablation", "all"): fig_ablation(L)
    if v in ("alpha", "all"): fig_alpha(L)
    if v in ("theory", "all"): fig_theory()
    if v in ("envmodel", "all"): fig_envmodel(L)
    if v == "play": make_play()
    if v == "all":
        args.png = f"{args.out}/play_frame.png"; args.frame = 12; make_play()
