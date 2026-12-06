"""The paper's Coin Game PROTOCOL  [Supp, Appendix E "Preparing opponents" and "Pre-training and Test"].

    python protocol.py all                  # opponents -> pretrain -> test -> report  (about 30-40 min on 2 cores)
    python protocol.py opponents|pretrain|test|report            # run one stage (each stage reads the previous one's files)
    python protocol.py all --quick          # 3-minute smoke test

STAGE 1  opponents   run independent PPO+PPO self-play 10 times ("we run independent PPO algorithm for 10 times").  During each run
                     store 26 snapshots of the red player: 20 -> training set, 3 -> validation set, 3 -> test set,
                     i.e. 200 / 30 / 30 opponents.  Early snapshots are clumsy, late ones cooperative -> diverse opponents.
STAGE 2  pretrain    "all methods are well trained with nu learning opponents of the training set": every agent plays against a pool of
                     nu = 4 LEARNING opponents drawn from the training set (the pool is redrawn periodically).  Three agents:
                         ppo    plain PPO
                         mbom   MBOM exactly as in the paper (Eq. 4)
                         recip  MBOM with proactive / reciprocal rollouts (config.RECIP: beta, eta)   [extension, not in the paper]
                     During this phase MBOM collects <s,a,a_opp,s',r> to fit Gamma (Eq. 2) and the level-0 IOP (Eq. 3).
STAGE 3  test        "the agent interacts with the opponents in the test set ... for 100 episodes, during which the environment model
                     is no longer trained and the agent continuously finetunes parameters."  Two opponent types here:
                         fixed   the test snapshot never changes
                         naive   the test snapshot keeps learning with PPO (a naive learner)
                     (reasoning learners and LOLA-DiCE / Meta-PG / Meta-MAPG are NOT implemented.)
                     MBOM acts on the MIXED opponent model (Eq. 6-8), never on the true opponent action.  Its policy is finetuned by
                     PPO, its level-0 IOP by Eq. (3) and the imagined levels are rebuilt (Algorithm 1 l.10-13) after every episode.
STAGE 4  report      adaptation curves, early/late scores, paired tests across test opponents -> results_protocol.txt, figures/fig_protocol.png
STAGE 5  zeroshot    (extension) agents pre-trained on a 3x3 board are evaluated on a 5x5 board with NO weight update: joint score and steal rates
                     (-> results_zeroshot.txt).  Grid size: --grid-size N for training; --train-grid / --test-grids for this stage.
Files: protocol/opponents.pt, protocol/pretrained_<kind>.pt, protocol/pretrain_<kind>.json, protocol/test_results.pkl
"""
import argparse, copy, json, os, pickle, sys, time
if "--grid-size" in sys.argv:                                   # must happen before `import config` (worker processes inherit it)
    os.environ["MBOM_GRID_SIZE"] = sys.argv[sys.argv.index("--grid-size") + 1]
import numpy as np
import torch
import multiprocessing as mp
import config as C
from env import CoinGame, EPISODE_LEN
from agents import PPOAgent, MBOMAgent, BayesianMixer, onehot
from search import AStarAgent
from env import OBS_DIM as OBS_DIM_

torch.set_num_threads(1)
PRETRAINED = ("ppo", "mbom", "recip")                          # agents that are trained
KINDS = PRETRAINED + ("astar",)                                  # + the classical-search baseline (needs no training, never learns)
NAMES = {"ppo": "PPO", "mbom": "MBOM", "recip": "MBOM + reciprocal rollouts", "astar": "A* (classical search)"}
def dir_for(n):
    """Output folder of the protocol trained on an n x n board (3 x 3 = the paper's setting keeps the original name)."""
    return "protocol" if n == 3 else f"protocol_n{n}"


# Decided at import time from sys.argv, NOT inside `__main__`: on Windows every worker process re-imports this file ("spawn"), and a value
# assigned only in the main process would be invisible to the workers.
DIR = "protocol_quick" if "--quick" in sys.argv else dir_for(C.GRID_SIZE)


def make_agent(kind):
    if kind == "astar":
        return AStarAgent()                                          # classical search baseline: no weights, no learning
    if kind == "ppo":
        return PPOAgent()
    if kind == "mbom":
        return MBOMAgent(0.0, 0.0)                                   # paper's Eq. (4): no shaping
    return MBOMAgent(C.RECIP["recip_beta"], C.RECIP["recip_eta"])      # reciprocal rollouts


def load_checkpoint(agent, path):
    try:
        agent.load_state_dict(torch.load(path))
    except RuntimeError as err:
        raise RuntimeError(f"{path} does not fit this code (it was probably trained with the old 29-number one-hot observation, "
                           f"the current observation has 14 numbers): re-run `python protocol.py pretrain` first.\n{err}") from None


def make_opponent(state):
    p = PPOAgent(); p.load_state_dict(state); return p


class ReasoningLearner:
    """The paper's third opponent type [Supp App. E]: "learns a model to predict the action of the agent and a policy conditioned on
    the predicted action".  predictor  q(a_agent | s)  trained by maximum likelihood (Table 4 opponent-model settings);
    policy  pi(a | s, a~)  with a~ ~ q, trained by PPO on the team reward.  It is a small MBOM-like agent without environment model / IOPs."""
    def __init__(self):
        from agents import mlp
        self.policy = PPOAgent(OBS_DIM_ + 4)
        self.pred = mlp(OBS_DIM_, 4, C.OPPONENT_MODEL["hidden"])
        self.opt = torch.optim.Adam(self.pred.parameters(), lr=C.OPPONENT_MODEL["lr"])
        self._xs = []

    @torch.no_grad()
    def act(self, o):
        at = torch.distributions.Categorical(logits=self.pred(o)).sample()           # what it believes the agent will do
        x = torch.cat([o, onehot(at)], -1); self._xs.append(x)
        return self.policy.act(x)

    @torch.no_grad()
    def probs(self, o):                                                                # marginal action distribution (used for KL stats)
        q = torch.softmax(self.pred(o), -1)
        return sum(q[:, k:k + 1] * self.policy.probs(torch.cat([o, onehot(torch.full((len(o),), k))], -1)) for k in range(4))

    def update(self, o, a_own, lp_own, r, a_agent):
        X = torch.stack(self._xs); self._xs = []
        self.policy.update(X, a_own, lp_own, r)                                        # PPO, conditioned on the predicted action
        O, A = o.reshape(-1, o.shape[-1]), a_agent.reshape(-1)
        for _ in range(C.OPPONENT_MODEL["n_updates"]):                                 # maximum likelihood (like Eq. 3)
            idx = torch.randint(0, len(O), (C.OPPONENT_MODEL["batch_size"],))
            loss = torch.nn.functional.cross_entropy(self.pred(O[idx]), A[idx])
            self.opt.zero_grad(); loss.backward(); self.opt.step()

    def state_dict(self):
        return {"policy": self.policy.state_dict(), "pred": self.pred.state_dict()}

    def load_state_dict(self, s):
        self.policy.load_state_dict(s["policy"]); self.pred.load_state_dict(s["pred"])


def make_reasoning(state):
    p = ReasoningLearner(); p.load_state_dict(state); return p


def opp_update(opp, T):
    """Let a learning opponent learn from the episode it just played (T from play_episode)."""
    if isinstance(opp, ReasoningLearner):
        opp.update(T["o"], T["a1"], T["lp1"], T["r"], T["a0"])
    else:
        opp.update(T["o"], T["a1"], T["lp1"], T["r"])


# ----------------------------------------------------------------------------------------------------------------------
# one 150-step episode of `agent` (blue, player 0) against `opp` (red, player 1)
# ----------------------------------------------------------------------------------------------------------------------
def play_episode(kind, agent, opp, env, mode):
    """mode 'prophetic' (pre-training): MBOM's policy is fed the TRUE opponent action, as in the paper's training.
       mode 'deploy' (test / validation): MBOM's policy is fed a sample of the Bayesian MIXTURE of its IOPs (Eq. 6-8).
       Returns (team score, trajectory tensors, stats of the opponent model)."""
    o = torch.tensor(env.reset()); rec = {k: [] for k in ("o", "x", "a0", "a1", "lp0", "lp1", "o2", "r")}; score = 0.0
    use_iop = kind not in ("ppo", "astar") and mode == "deploy"
    mixer = BayesianMixer(2, 1, "bayes") if use_iop else None
    kl, acc, alphas = [], [], []
    coins = opp_steals = agent_steals = 0                                     # collection statistics for the steal rates
    for _ in range(EPISODE_LEN):
        a1, lp1 = opp.act(o)
        if kind in ("ppo", "astar"):
            x = o; a0, lp0 = agent.act(x)
        elif not use_iop:
            x = torch.cat([o, onehot(a1)], -1); a0, lp0 = agent.policy.act(x)
        else:
            probs = agent.iop_probs(o, "br")[:, [0, 1]]                       # pi_0, pi_1 (Eq. 3, Algorithm 1)
            q = mixer.mix(probs)                                              # Eq. (6)
            at = torch.distributions.Categorical(probs=q).sample()
            x = torch.cat([o, onehot(at)], -1); a0, lp0 = agent.policy.act(x)
            tp = opp.probs(o)
            kl.append(float((tp * (torch.log(tp + 1e-8) - torch.log(q + 1e-8))).sum(1).mean())); acc.append(float(q.argmax(1) == a1))
            alphas.append(mixer.alpha()[0].numpy())
        o2, rb, rr, _, info = env.step(a0.numpy(), a1.numpy()); o2 = torch.tensor(o2)
        r = torch.tensor(rb + rr)                                             # A4: team reward
        gb, gr, col = bool(info["got_blue"][0]), bool(info["got_red"][0]), int(info["coin_color"][0])
        coins += gb or gr; opp_steals += gr and col == 0; agent_steals += gb and col == 1   # colour 0 = blue coin, 1 = red coin
        if mixer is not None:
            mixer.update(probs, a1)                                           # Eq. (7)
        for k, v in zip(rec, (o, x, a0, a1, lp0, lp1, o2, r)):
            rec[k].append(v)
        score += float(r[0]); o = o2
    T = {k: torch.stack(v) for k, v in rec.items()}
    stats = dict(kl=float(np.mean(kl)) if kl else None, acc=float(np.mean(acc)) if acc else None,
                 alpha=np.mean(alphas, 0).tolist() if alphas else None, coins=coins, opp_steals=opp_steals, agent_steals=agent_steals)
    return score, T, stats


def learn(kind, agent, T, freeze_env_model):
    """One update of the agent from the episode it just played."""
    if kind == "astar":
        return                                                                     # classical search does not learn
    if kind == "ppo":
        agent.update(T["x"], T["a0"], T["lp0"], T["r"]); return
    agent.policy.update(T["x"], T["a0"], T["lp0"], T["r"])
    flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in T.items()}
    agent.store(flat["o"], flat["a0"], flat["a1"], flat["o2"], flat["r"])      # buffer D
    if not freeze_env_model:
        agent.fit_environment_model()                                          # Eq. (2)  (Algorithm 1 line 5)
    agent.fit_level0()                                                         # Eq. (3)
    agent.build_iops(flat["o"])                                                # Algorithm 1 lines 10-13


# ----------------------------------------------------------------------------------------------------------------------
# STAGE 1: opponents
# ----------------------------------------------------------------------------------------------------------------------
def gen_opponent_run(task):
    run_id, n_snap, every = task
    torch.manual_seed(1000 + run_id); np.random.seed(1000 + run_id)
    env, blue, red, snaps = CoinGame(1, 1000 + run_id), PPOAgent(), PPOAgent(), []
    for it in range(1, n_snap * every + 1):
        o = torch.tensor(env.reset()); rec = {k: [] for k in ("o", "a0", "a1", "lp0", "lp1", "r")}
        for _ in range(EPISODE_LEN):
            a0, lp0 = blue.act(o); a1, lp1 = red.act(o)
            o2, rb, rr, _, _ = env.step(a0.numpy(), a1.numpy())
            for k, v in zip(rec, (o, a0, a1, lp0, lp1, torch.tensor(rb + rr))):
                rec[k].append(v)
            o = torch.tensor(o2)
        T = {k: torch.stack(v) for k, v in rec.items()}
        blue.update(T["o"], T["a0"], T["lp0"], T["r"]); red.update(T["o"], T["a1"], T["lp1"], T["r"])
        if it % every == 0:
            snaps.append(dict(run=run_id, iter=it, state=copy.deepcopy(red.state_dict())))
    return run_id, snaps


def stage_opponents(a):
    n_snap = a.n_train_per_run + a.n_val_per_run + a.n_test_per_run
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        res = dict(pool.imap_unordered(gen_opponent_run, [(r, n_snap, a.snap_every) for r in range(a.opp_runs)]))
    sets = dict(train=[], val=[], test=[])
    for r in range(a.opp_runs):
        perm = np.random.RandomState(r).permutation(n_snap); s = res[r]
        for name, idx in (("test", perm[:a.n_test_per_run]), ("val", perm[a.n_test_per_run:a.n_test_per_run + a.n_val_per_run]),
                          ("train", perm[a.n_test_per_run + a.n_val_per_run:])):
            sets[name] += [s[i] for i in sorted(idx)]
    os.makedirs(DIR, exist_ok=True); torch.save(sets, f"{DIR}/opponents.pt")
    print(f"opponents: train {len(sets['train'])}  val {len(sets['val'])}  test {len(sets['test'])}   ({time.time() - t0:.0f}s)", flush=True)
    # how different are they?  score of the team when the opponent plays with a fixed PPO-blue is not meaningful, so report how
    # cooperative each snapshot is against a random blue player: it only serves as a diversity check.
    env = CoinGame(200, 7); sc = []
    for o_ in sets["test"]:
        opp = make_opponent(o_["state"]); o = torch.tensor(env.reset()); s = np.zeros(200)
        for _ in range(EPISODE_LEN):
            a1, _ = opp.act(o); a0 = torch.randint(0, 4, (200,))
            o, rb, rr, _, _ = env.step(a0.numpy(), a1.numpy()); o = torch.tensor(o); s += rb + rr
        sc.append(s.mean())
    print(f"diversity check (team score of each test opponent vs a RANDOM blue player): min {min(sc):.1f} mean {np.mean(sc):.1f} max {max(sc):.1f}")


def gen_reasoning_run(task):
    run_id, iters = task
    torch.manual_seed(50000 + run_id); np.random.seed(50000 + run_id)
    env, blue, red = CoinGame(1, 50000 + run_id), PPOAgent(), ReasoningLearner()
    for it in range(iters):
        o = torch.tensor(env.reset()); rec = {k: [] for k in ("o", "a0", "a1", "lp0", "lp1", "r")}
        for _ in range(EPISODE_LEN):
            a0, lp0 = blue.act(o); a1, lp1 = red.act(o)
            o2, rb, rr, _, _ = env.step(a0.numpy(), a1.numpy())
            for k, v in zip(rec, (o, a0, a1, lp0, lp1, torch.tensor(rb + rr))):
                rec[k].append(v)
            o = torch.tensor(o2)
        T = {k: torch.stack(v) for k, v in rec.items()}
        blue.update(T["o"], T["a0"], T["lp0"], T["r"]); red.update(T["o"], T["a1"], T["lp1"], T["r"], T["a0"])
    return run_id, dict(run=run_id, iter=iters, state=copy.deepcopy(red.state_dict()))


def stage_reasoning(a):
    """30 independent reasoning learners, trained like the other opponents (against a co-learning PPO agent); test set only."""
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        res = dict(pool.imap_unordered(gen_reasoning_run, [(r, a.reasoning_iters) for r in range(a.n_reasoning)]))
    os.makedirs(DIR, exist_ok=True); torch.save([res[r] for r in range(a.n_reasoning)], f"{DIR}/reasoning.pt")
    print(f"reasoning learners: {len(res)} trained ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# STAGE 2: pre-training
# ----------------------------------------------------------------------------------------------------------------------
def pretrain_one(task):
    kind, seed, iters, nu, a_ = task
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.RandomState(seed)
    sets = torch.load(f"{DIR}/opponents.pt"); train, val = sets["train"], sets["val"]
    agent, env, venv = make_agent(kind), CoinGame(1, seed), CoinGame(1, 5000 + seed)
    pool, log, t0 = [], dict(kind=kind, train_score=[], val_iter=[], val_score=[]), time.time()
    for it in range(iters + 1):
        if it % a_.val_every == 0:                                           # generalisation to UNSEEN (validation) opponents
            sc = [play_episode(kind, agent, make_opponent(v["state"]), venv, "deploy")[0] for v in val[::3]]
            log["val_iter"].append(it); log["val_score"].append(float(np.mean(sc)))
            if seed == 0:
                print(f"[pretrain {kind}] iter {it:4d}  validation score {log['val_score'][-1]:6.1f}  ({time.time() - t0:.0f}s)", flush=True)
        if it == iters:
            break
        if it % 100 == 0:                                                    # redraw the nu learning opponents from the training set
            pool = [make_opponent(train[i]["state"]) for i in rng.choice(len(train), nu, replace=False)]
        opp = pool[rng.randint(nu)]
        score, T, _ = play_episode(kind, agent, opp, env, "prophetic")
        opp_update(opp, T)                                                   # the training opponents are LEARNING opponents
        learn(kind, agent, T, freeze_env_model=False)
        log["train_score"].append(score)
    torch.save(agent.state_dict(), f"{DIR}/pretrained_{kind}_s{seed}.pt")
    json.dump(log, open(f"{DIR}/pretrain_{kind}_s{seed}.json", "w"))
    return kind, seed, time.time() - t0


def stage_pretrain(a):
    tasks = [(k, s, a.pretrain_iters, a.nu, a) for s in range(a.seeds) for k in PRETRAINED]
    with mp.Pool(a.workers) as pool:
        for kind, seed, sec in pool.imap_unordered(pretrain_one, tasks):
            print(f"pretrained {kind} seed {seed} in {sec:.0f}s", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# STAGE 3: test
# ----------------------------------------------------------------------------------------------------------------------
def test_one(task):
    kind, seed, opp_type, idx, episodes = task
    torch.manual_seed(7000 + seed * 100 + idx); np.random.seed(7000 + seed * 100 + idx)
    agent = make_agent(kind)
    if kind in PRETRAINED:
        load_checkpoint(agent, f"{DIR}/pretrained_{kind}_s{seed}.pt")
    if opp_type == "reasoning":
        opp = make_reasoning(torch.load(f"{DIR}/reasoning.pt")[idx]["state"])
    else:
        opp = make_opponent(torch.load(f"{DIR}/opponents.pt")["test"][idx]["state"])
    env = CoinGame(1, 9000 + idx)                                                       # same game seed for every agent -> paired
    scores, kls, accs, alphas = [], [], [], []
    for ep in range(episodes):
        score, T, st = play_episode(kind, agent, opp, env, "deploy")
        scores.append(score); kls.append(st["kl"]); accs.append(st["acc"]); alphas.append(st["alpha"])
        learn(kind, agent, T, freeze_env_model=True)                         # environment model is no longer trained
        if opp_type in ("naive", "reasoning"):
            opp_update(opp, T)                                               # learning opponents keep learning (PPO / PPO + predictor)
    return dict(kind=kind, seed=seed, opp_type=opp_type, idx=idx, scores=scores, kl=kls, acc=accs, alpha=alphas)


def stage_test(a):
    types, kinds = a.opp_types.split(","), a.kinds.split(",")
    sizes = {"fixed": len(torch.load(f"{DIR}/opponents.pt")["test"]), "naive": len(torch.load(f"{DIR}/opponents.pt")["test"]),
             "reasoning": len(torch.load(f"{DIR}/reasoning.pt")) if "reasoning" in types else 0}
    tasks = []
    for t in types:
        n = sizes[t]; idxs = list(range(0, n, max(1, n // a.n_test)))[:a.n_test]
        tasks += [(k, s, t, i, a.test_episodes) for s in range(a.seeds) for i in idxs for k in kinds]
    out, t0 = [], time.time()
    with mp.Pool(a.workers) as pool:
        for j, r in enumerate(pool.imap_unordered(test_one, tasks), 1):
            out.append(r)
            if j % 10 == 0 or j == len(tasks):
                print(f"test {j}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
    path = f"{DIR}/test_results.pkl"                                                   # merge with earlier results of other opponent types
    old = [r for r in pickle.load(open(path, "rb")) if not (r["opp_type"] in types and r["kind"] in kinds)] if os.path.exists(path) else []
    pickle.dump(old + out, open(path, "wb"))


# ----------------------------------------------------------------------------------------------------------------------
# STAGE 5: zero-shot cross-grid evaluation (extension)
# ----------------------------------------------------------------------------------------------------------------------
def _flat_params(x):
    """All tensors of a (nested) state dict as one vector - used to prove that zero-shot evaluation changed no weight."""
    if isinstance(x, torch.Tensor):
        return [x.detach().flatten().double()]
    items = x.values() if isinstance(x, dict) else x
    return [t for v in items for t in _flat_params(v)]


def zero_shot_one(task):
    """Evaluate a pre-trained agent on a `test_n` x `test_n` board with NO learning of any kind: no PPO step, no environment-model or IOP
    update, no rebuilding of the imagined levels.  Only the constants that depend on N (coordinate decoding, k, gamma) are re-targeted."""
    kind, seed, idx, train_dir, test_n, episodes = task
    torch.manual_seed(31000 + seed * 100 + idx); np.random.seed(31000 + seed * 100 + idx)
    agent = make_agent(kind)
    if kind in PRETRAINED:
        load_checkpoint(agent, f"{train_dir}/pretrained_{kind}_s{seed}.pt")
    flat = _flat_params(agent.state_dict()); before = torch.cat(flat) if flat else torch.zeros(0, dtype=torch.double)
    if kind not in ("ppo",):
        agent.set_grid(test_n)
    opp = make_opponent(torch.load(f"{train_dir}/opponents.pt")["test"][idx]["state"])     # fixed (non-learning) test opponent
    env = CoinGame(1, 31000 + idx, test_n)                                                # same game seeds for every agent -> paired
    res = [play_episode(kind, agent, opp, env, "deploy") for _ in range(episodes)]         # play only, no learn()
    flat = _flat_params(agent.state_dict()); unchanged = bool(torch.equal(before, torch.cat(flat) if flat else torch.zeros(0, dtype=torch.double)))
    coins = np.array([r[2]["coins"] for r in res], float)
    safe = lambda x: np.where(coins > 0, x / np.maximum(coins, 1), np.nan)
    return dict(kind=kind, seed=seed, idx=idx, grid=test_n, scores=[r[0] for r in res], coins=coins.tolist(),
                opp_steal_rate=float(np.nanmean(safe(np.array([r[2]["opp_steals"] for r in res], float)))),
                agent_steal_rate=float(np.nanmean(safe(np.array([r[2]["agent_steals"] for r in res], float)))),
                kl=[r[2]["kl"] for r in res], weights_unchanged=unchanged)


def stage_zeroshot(a):
    """Zero-shot cross-grid evaluation:  models pre-trained on a --train-grid board are evaluated, unchanged, on every --test-grids board."""
    from scipy import stats
    from env import reference_score
    train_dir = DIR if a.train_grid == a.grid_size else dir_for(a.train_grid); sets = torch.load(f"{train_dir}/opponents.pt"); n = len(sets["test"])
    idxs = list(range(0, n, max(1, n // a.n_test)))[:a.n_test]
    tasks = [(k, s, i, train_dir, g, a.zs_episodes) for g in a.test_grids for s in range(a.seeds) for i in idxs for k in KINDS]
    out, t0 = [], time.time()
    with mp.Pool(a.workers) as pool:
        for j, r in enumerate(pool.imap_unordered(zero_shot_one, tasks), 1):
            out.append(r)
            if j % 20 == 0 or j == len(tasks):
                print(f"zero-shot {j}/{len(tasks)}  ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump(out, open(f"{train_dir}/zeroshot_results.pkl", "wb"))
    lines = []; P = lambda x="": (print(x), lines.append(x))
    P(f"Zero-shot cross-grid evaluation: agents pre-trained on {a.train_grid}x{a.train_grid}, evaluated on {a.test_grids} with NO weight update.")
    P(f"Weights bit-identical before/after evaluation in every run: {all(r['weights_unchanged'] for r in out)}")
    P(f"{len(idxs)} unseen fixed test opponents x {a.zs_episodes} episodes per agent and board.  Opponents are also the {a.train_grid}x{a.train_grid}-trained snapshots.")
    P("joint score = team reward per 150-step episode;  % of cooperative = score / score of the hand-coded cooperative policy on that board;")
    P("opponent steal rate = share of collected coins that the OPPONENT took although they were the agent's colour;  agent wrong-colour rate = the agent took the opponent's colour.\n")
    S = {}
    for g in a.test_grids:
        coop = reference_score("cooperative", grid_size=g)[0]
        P(f"== board {g}x{g}   (cooperative reference {coop:.1f}) ==")
        for k in KINDS:
            rows = sorted([r for r in out if r["kind"] == k and r["grid"] == g], key=lambda r: (r["seed"], r["idx"]))
            S[k, g] = np.array([np.mean(r["scores"]) for r in rows])
            P(f"  {NAMES[k]:28s} joint score {S[k, g].mean():6.1f}  ({100 * S[k, g].mean() / coop:5.1f}% of cooperative)   "
              f"opp steal rate {np.mean([r['opp_steal_rate'] for r in rows]):.3f}   agent wrong-colour rate {np.mean([r['agent_steal_rate'] for r in rows]):.3f}   "
              f"coins/episode {np.mean([np.mean(r['coins']) for r in rows]):5.1f}")
        for x, y in (("mbom", "ppo"), ("recip", "ppo"), ("recip", "mbom"), ("mbom", "astar"), ("ppo", "astar")):
            d = S[x, g] - S[y, g]; p = stats.ttest_rel(S[x, g], S[y, g])[1] if len(d) > 1 else float("nan")
            P(f"  paired {NAMES[x]} - {NAMES[y]}: {d.mean():+5.2f}  (p = {p:.3f}, wins {int((d > 0).sum())}/{len(d)})")
        P()
    open("results_zeroshot.txt", "w").write("\n".join(lines) + "\n"); print("wrote results_zeroshot.txt")


# ----------------------------------------------------------------------------------------------------------------------
# STAGE 4: report
# ----------------------------------------------------------------------------------------------------------------------
def stage_report(a):
    from scipy import stats
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = pickle.load(open(f"{DIR}/test_results.pkl", "rb")); lines = []
    P = lambda s="": (print(s), lines.append(s))
    COL = {"ppo": "#257de0", "mbom": "#f47230", "recip": "#2a9d8f", "astar": "#6b6b6b"}; LS = {"ppo": "-", "mbom": "-", "recip": "--", "astar": ":"}
    sm = lambda x, w=5: np.convolve(np.pad(x, (w // 2, w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    ep_n = min(len(r["scores"]) for r in R)                                  # agents may have been tested for different numbers of episodes
    for r in R:
        for key in ("scores", "kl", "acc", "alpha"):
            r[key] = r[key][:ep_n]
    early, late = slice(0, 10), slice(ep_n - 20, ep_n)
    types = [t for t in ("fixed", "naive", "reasoning") if any(r["opp_type"] == t for r in R)]
    kinds = [k for k in KINDS if any(r["kind"] == k for r in R)]            # only agents that have results (old pickles lack A*)
    fig, axes = plt.subplots(1, len(types), figsize=(4.4 * len(types) + 0.5, 4.4), sharey=True, squeeze=False); axes = axes[0]
    P(f"Test phase: {ep_n} episodes per opponent; scores are the TEAM score of each online episode (the agent keeps learning).")
    P("early = mean of episodes 1-10, late = mean of the last 20; 'paired' = same test opponent and game seeds for every agent.\n")
    for ax, typ in zip(axes, types):
        S = {}
        for k in kinds:
            rows = sorted([r for r in R if r["kind"] == k and r["opp_type"] == typ], key=lambda r: (r["seed"], r["idx"]))
            if k == "astar":                                                # A* has no seed and may have been run on more opponents: align it with the
                by_idx = {r["idx"]: r for r in rows}                       # (seed, opponent) pairs of the learned agents so paired tests line up
                keys = sorted({(r["seed"], r["idx"]) for r in R if r["kind"] != "astar" and r["opp_type"] == typ})
                rows = [by_idx[i] for _, i in keys if i in by_idx] if keys else rows
            S[k] = np.array([r["scores"] for r in rows])
            m = S[k].mean(0); se = S[k].std(0) / np.sqrt(len(S[k]))
            ax.plot(sm(m), color=COL[k], ls=LS[k], lw=2, label=NAMES[k]); ax.fill_between(range(ep_n), sm(m - se), sm(m + se), color=COL[k], alpha=.15, lw=0)
        ax.set_title(f"{typ} opponents (n = {len(S[kinds[0]])} test opponents)", fontsize=10, fontweight="bold"); ax.set_xlabel("test episode"); ax.grid(alpha=.25)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        P(f"== {typ} opponents ({len(S[kinds[0]])} agent-opponent pairs) ==")
        for k in kinds:
            P(f"  {NAMES[k]:28s} early {S[k][:, early].mean():6.1f}   late {S[k][:, late].mean():6.1f}   all {S[k].mean():6.1f}")
        for a_, b_ in (("mbom", "ppo"), ("recip", "ppo"), ("recip", "mbom"), ("mbom", "astar"), ("ppo", "astar")):
            if a_ not in kinds or b_ not in kinds:
                continue
            d = S[a_].mean(1) - S[b_].mean(1); t, p = stats.ttest_rel(S[a_].mean(1), S[b_].mean(1))
            P(f"  paired {NAMES[a_]} - {NAMES[b_]}: mean {d.mean():+5.2f} (95% CI +-{1.96 * d.std() / np.sqrt(len(d)):.2f}), p = {p:.3f}, wins {int((d > 0).sum())}/{len(d)}")
        P()
    axes[0].set_ylabel("team score per episode"); axes[0].legend(frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "Pre-trained on the 200 training opponents, then adapting to unseen test opponents (environment model frozen).  Band = s.e.m. over test opponents.", fontsize=8, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); os.makedirs("figures", exist_ok=True); fig.savefig("figures/fig_protocol.png", dpi=160)
    P("== opponent-model quality at test time (MBOM variants) ==")
    for k in ("mbom", "recip"):
        kl = np.nanmean([np.mean(r["kl"]) for r in R if r["kind"] == k]); ac = np.nanmean([np.mean(r["acc"]) for r in R if r["kind"] == k])
        al = np.mean([np.mean(r["alpha"], 0) for r in R if r["kind"] == k], 0)
        P(f"  {NAMES[k]:28s} KL {kl:.3f}  top-1 accuracy {ac:.2f}  mean alpha (level0, level1) = ({al[0]:.2f}, {al[1]:.2f})")
    open("results_protocol.txt", "w").write("\n".join(lines) + "\n"); print("wrote results_protocol.txt, figures/fig_protocol.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["opponents", "reasoning", "pretrain", "test", "report", "zeroshot", "all"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=1, help="independent pre-trainings per agent")
    ap.add_argument("--opp-runs", type=int, default=10); ap.add_argument("--snap-every", type=int, default=10)
    ap.add_argument("--n-train-per-run", type=int, default=20); ap.add_argument("--n-val-per-run", type=int, default=3)
    ap.add_argument("--n-test-per-run", type=int, default=3)
    ap.add_argument("--nu", type=int, default=4, help="learning opponents in the pre-training pool")
    ap.add_argument("--pretrain-iters", type=int, default=600); ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--test-episodes", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=15, help="how many of the 30 test opponents to use (per opponent type)")
    ap.add_argument("--opp-types", default="fixed,naive", help="test opponent types: fixed,naive,reasoning (test results of other types are kept)")
    ap.add_argument("--kinds", default=",".join(KINDS), help="test stage: which agents to run (ppo,mbom,recip,astar); results of the others are kept")
    ap.add_argument("--n-reasoning", type=int, default=30); ap.add_argument("--reasoning-iters", type=int, default=260)
    ap.add_argument("--grid-size", type=int, default=C.GRID_SIZE, help="board size N used for opponents / pre-training / test (3 = paper)")
    ap.add_argument("--train-grid", type=int, default=3, help="zeroshot stage: board size the evaluated models were trained on")
    ap.add_argument("--test-grids", type=int, nargs="+", default=[3, 5], help="zeroshot stage: boards to evaluate on")
    ap.add_argument("--zs-episodes", type=int, default=20, help="zeroshot stage: episodes per agent, opponent and board")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if os.environ.get("MBOM_FORCE_SPAWN"):                          # test hook: reproduce Windows' process start-up on Linux
        mp.set_start_method("spawn", force=True)
    if a.quick:
        a.opp_runs, a.snap_every, a.n_train_per_run, a.n_val_per_run, a.n_test_per_run = 3, 2, 4, 1, 2
        a.pretrain_iters, a.val_every, a.test_episodes, a.n_test = 40, 20, 8, 4
        a.n_reasoning, a.reasoning_iters, a.opp_types = 4, 20, "fixed,naive,reasoning"
        a.zs_episodes = 4; a.train_grid = a.grid_size
    stages = ["opponents", "reasoning", "pretrain", "test", "report", "zeroshot"] if a.stage == "all" else [a.stage]
    for s in stages:
        print(f"\n######## stage: {s} ########", flush=True); globals()[f"stage_{s}"](a)
