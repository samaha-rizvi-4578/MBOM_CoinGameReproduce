"""Training + evaluation protocol for the Coin Game (paper Sec. 5.3, Fig. 4b, Sec. 5.4, Fig. 3, Appendix B/C).

    python train.py                      # 5 seeds x {PPO+PPO, MBOM+PPO}, 200 iterations each  (~5 min on 2 CPU cores)
    python train.py --quick              # 2 seeds, 30 iterations (smoke test)

Protocol
  * One iteration = one 150-step episode (A5).  Agent 0 (blue) is MBOM or PPO; its partner (red) is a co-learning PPO agent.
  * MBOM trains its conditional policy on rollouts in which the TRUE partner action is the policy input (prophetic, as in the
    paper / released trainer.py), then updates Gamma (Eq. 2), the level-0 IOP (Eq. 3) and rebuilds the imagined levels
    (Algorithm 1 lines 9-13) from the real states of that episode.
  * Every `eval_every` iterations the CURRENT agents are evaluated on 50 fresh episodes WITHOUT learning and WITHOUT knowing the
    partner's action (the policy sees a sample of the mixed IOP).  The same trained agent is evaluated under every ablation in
    config.MODES, so differences between modes are due to the opponent model only.
Outputs: runs/seed<k>/{mbom,ppo}.json (learning curves, metrics) and runs/seed<k>/{mbom,ppo}.pt (trained weights).
"""
import argparse, json, os, sys, time
if "--grid-size" in sys.argv:                                   # must happen before `import config` (workers inherit the variable)
    os.environ["MBOM_GRID_SIZE"] = sys.argv[sys.argv.index("--grid-size") + 1]
import numpy as np
import torch
import torch.nn.functional as F
import multiprocessing as mp
import config as C
from env import CoinGame, EPISODE_LEN, BLUE_POS, RED_POS, COIN_POS
from agents import PPOAgent, MBOMAgent, BayesianMixer, onehot
from search import AStarAgent

torch.set_num_threads(1)


# ----------------------------------------------------------------------------------------------------------------------
# evaluation (no learning)
# ----------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_ppo(agent, partner, n_episodes=50, seed=12345):
    env = CoinGame(n_episodes, seed); o = torch.tensor(env.reset()); score = np.zeros(n_episodes)
    for _ in range(EPISODE_LEN):
        a0, _ = agent.act(o); a1, _ = partner.act(o)
        o, rb, rr, _, _ = env.step(a0.numpy(), a1.numpy()); o = torch.tensor(o); score += rb + rr
    return dict(score=float(score.mean()))


def evaluate_astar(partner, n_episodes=50, seed=12345):
    """Classical-search baseline (search.py): blue plans with A*, no learning at all, against the same partner and the same game
    seeds as evaluate_ppo / evaluate_mbom.  Gives a non-learning reference line for the learning curves."""
    env = CoinGame(n_episodes, seed); o = torch.tensor(env.reset()); score = np.zeros(n_episodes); agent = AStarAgent(env.G)
    for _ in range(EPISODE_LEN):
        a0, _ = agent.act(o); a1, _ = partner.act(o)
        o, rb, rr, _, _ = env.step(a0.numpy(), a1.numpy()); o = torch.tensor(o); score += rb + rr
    return dict(score=float(score.mean()))


@torch.no_grad()
def evaluate_mbom(mb, partner, mode, n_episodes=50, seed=12345, record=False):
    """Deployed MBOM.  Returns the team score, the KL between the partner's TRUE action distribution and the opponent model's
    prediction (the 'Error' of Table 2), the top-1 accuracy of that prediction, the mean mixing weights alpha and (if record)
    a per-step trace of everything MBOM 'thinks' for game 0 -- this trace is what visualize.py animates."""
    B = n_episodes; env = CoinGame(B, seed); o = torch.tensor(env.reset())
    levels, iop_set, mixing, _ = C.MODES[mode]
    mixer = None if mode == "pro" else BayesianMixer(len(levels), B, mixing)
    score, kl, acc, alphas, frames = np.zeros(B), [], [], [], []
    for t in range(EPISODE_LEN):
        a1, _ = partner.act(o); true_p = partner.probs(o)                       # the partner really acts like this
        if mode == "pro":
            at = a1; q = onehot(a1); probs = None
        else:
            probs = mb.iop_probs(o, iop_set)[:, levels]                          # (B, L, A): pi_m(. | s)
            q = mixer.mix(probs)                                                 # Eq. (6)
            at = torch.distributions.Categorical(probs=q).sample()               # predicted opponent action fed to the policy
            kl.append((true_p * (torch.log(true_p + 1e-8) - torch.log(q + 1e-8))).sum(1).mean().item())
            acc.append((q.argmax(1) == a1).float().mean().item())
            alphas.append(mixer.alpha().mean(0).numpy())
        pol_in = torch.cat([o, onehot(at)], -1)
        a0 = torch.distributions.Categorical(logits=mb.policy.pi(pol_in)).sample()
        if record:                                                               # game 0 only (call with n_episodes=1)
            cand = torch.arange(C.N_ACTIONS)
            gamma_r = mb.env_model(o[:1].repeat(C.N_ACTIONS, 1), a0[:1].repeat(C.N_ACTIONS), cand)[1].numpy()
            values = mb.imagined_values(o[:1], mb.iops[0])[0].numpy()            # Eq. (4) values from the level-0 view
            fr = dict(t=t, p_blue=env.p_blue[0].copy(), p_red=env.p_red[0].copy(), coin=env.coin[0].copy(),
                      coin_color=int(env.coin_color[0]), a_blue=int(a0[0]), a_red=int(a1[0]), predicted=int(at[0]),
                      true_probs=true_p[0].numpy(), q=q[0].numpy(), agent_probs=F.softmax(mb.policy.pi(pol_in), -1)[0].numpy(),
                      true_reward=env.counterfactual_team_reward(a0.numpy())[0], model_reward=gamma_r, values=values,
                      iop_probs=None if probs is None else probs[0].numpy(), levels=levels,
                      alpha=None if mixer is None else mixer.alpha()[0].numpy())
        o2, rb, rr, _, info = env.step(a0.numpy(), a1.numpy())
        if mixer is not None:
            post = mixer.update(probs, a1)                                       # Eq. (7)
        if record:
            fr.update(r_blue=float(rb[0]), r_red=float(rr[0]), got_blue=bool(info["got_blue"][0]),
                      got_red=bool(info["got_red"][0]), posterior=None if mixer is None else post[0].numpy())
            frames.append(fr)
        score += rb + rr; o = torch.tensor(o2)
    return dict(score=float(score.mean()), kl=float(np.mean(kl)) if kl else 0.0, acc=float(np.mean(acc)) if acc else 1.0,
                alpha=np.mean(alphas, 0).tolist() if alphas else [], frames=frames)


@torch.no_grad()
def env_model_samples(mb, partner=None, n_envs=200, steps=30, seed=999):
    """Transitions: learned model Gamma (Eq. 2) vs the true environment.  partner=None -> uniformly random actions (off-distribution:
    Gamma never saw such play); partner given -> the trained agents' own actions (the distribution Gamma was trained on and is used on)."""
    N = mb.grid_size; env = CoinGame(n_envs, seed, N); o = torch.tensor(env.reset()); rows = {k: [] for k in
        ("r_true", "r_hat", "blue_ok", "red_ok", "coin_ok")}
    for _ in range(steps):
        if partner is None:
            a0, a1 = torch.randint(0, C.N_ACTIONS, (n_envs,)), torch.randint(0, C.N_ACTIONS, (n_envs,))
        else:
            a1, _ = partner.act(o); a0, _ = mb.policy.act(torch.cat([o, onehot(a1)], -1))
        s2_hat, r_hat = mb.env_model(o, a0, a1)
        o2, rb, rr, _, info = env.step(a0.numpy(), a1.numpy()); o2 = torch.tensor(o2)
        kept = ~(info["got_blue"] | info["got_red"])                              # coin unchanged -> its position is predictable
        rows["r_true"].append(torch.tensor(rb + rr)); rows["r_hat"].append(r_hat)
        cell = lambda x, sl: torch.round(x[:, sl] * N)                          # decode coordinates / N -> cell
        rows["blue_ok"].append((cell(s2_hat, BLUE_POS) == cell(o2, BLUE_POS)).all(1).float())
        rows["red_ok"].append((cell(s2_hat, RED_POS) == cell(o2, RED_POS)).all(1).float())
        rows["coin_ok"].append(torch.where(torch.tensor(kept), (cell(s2_hat, COIN_POS) == cell(o2, COIN_POS)).all(1).float(),
                                           torch.full((n_envs,), float("nan"))))
        o = o2
    return {k: torch.cat(v).numpy() for k, v in rows.items()}


def env_model_diagnostics(mb, partner):
    out = {}
    for tag, p in (("on_policy", partner), ("random_play", None)):
        d = env_model_samples(mb, p)
        out[tag] = dict(reward_mae=float(np.abs(d["r_true"] - d["r_hat"]).mean()),
                        reward_mae_baseline=float(np.abs(d["r_true"] - d["r_true"].mean()).mean()),
                        reward_rate=float((d["r_true"] != 0).mean()),
                        blue_next_cell_acc=float(d["blue_ok"].mean()), red_next_cell_acc=float(d["red_ok"].mean()),
                        coin_cell_acc_if_kept=float(np.nanmean(d["coin_ok"])))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------------------
def run(task):
    seed, kind, iters, eval_every, out, recip = task
    torch.manual_seed(seed); np.random.seed(seed)
    env, partner = CoinGame(1, seed), PPOAgent()
    # recip=True -> proactive/reciprocal rollouts with config.RECIP beta/eta; recip=False -> the paper's original Eq. (4)
    agent = (MBOMAgent(*( (C.RECIP["recip_beta"], C.RECIP["recip_eta"]) if recip else (0.0, 0.0) )) if kind == "mbom" else PPOAgent())
    log = dict(seed=seed, kind=kind, iters=[], train_score=[], eval={}, alpha_mean=[])
    t0 = time.time()
    for it in range(iters + 1):
        if it % eval_every == 0:
            log["iters"].append(it)
            if kind == "ppo":
                log["eval"].setdefault("ppo", dict(score=[]))["score"].append(evaluate_ppo(agent, partner)["score"])
            else:
                for mode in C.MODES:
                    r = evaluate_mbom(agent, partner, mode)
                    e = log["eval"].setdefault(mode, dict(score=[], kl=[], acc=[]))
                    e["score"].append(r["score"]); e["kl"].append(r["kl"]); e["acc"].append(r["acc"])
                    if mode == "mbom":
                        log["alpha_mean"].append(r["alpha"])
            if seed == 0 and it % 50 == 0:
                key = "ppo" if kind == "ppo" else "mbom"
                print(f"[{kind}] seed {seed} iter {it:3d} deployed score {log['eval'][key]['score'][-1]:6.1f} ({time.time() - t0:.0f}s)", flush=True)
        if it == iters:
            break
        # ---- one 150-step episode (A5) ----
        o = torch.tensor(env.reset()); rec = {k: [] for k in ("o", "x", "a0", "a1", "lp0", "lp1", "o2", "r")}; score = 0.0
        for _ in range(EPISODE_LEN):
            a1, lp1 = partner.act(o)
            if kind == "mbom":
                x = torch.cat([o, onehot(a1)], -1); a0, lp0 = agent.policy.act(x)        # prophetic input (true partner action)
            else:
                x = o; a0, lp0 = agent.act(x)
            o2, rb, rr, _, _ = env.step(a0.numpy(), a1.numpy()); o2 = torch.tensor(o2)
            r = torch.tensor(rb + rr)                                                    # A4: team reward for both agents
            for k, v in zip(rec, (o, x, a0, a1, lp0, lp1, o2, r)):
                rec[k].append(v)
            score += float(r[0]); o = o2
        T = {k: torch.stack(v) for k, v in rec.items()}
        partner.update(T["o"], T["a1"], T["lp1"], T["r"])
        if kind == "mbom":
            agent.policy.update(T["x"], T["a0"], T["lp0"], T["r"])
            flat = {k: torch.cat(v) for k, v in rec.items()}
            agent.store(flat["o"], flat["a0"], flat["a1"], flat["o2"], flat["r"])
            agent.fit_environment_model()                                                # Algorithm 1 line 5
            agent.fit_level0()                                                           # line 9
            agent.build_iops(flat["o"])                                                  # lines 10-13
        else:
            agent.update(T["x"], T["a0"], T["lp0"], T["r"])
        log["train_score"].append(score)
    os.makedirs(f"{out}/seed{seed}", exist_ok=True)
    if kind == "mbom":
        log["env_model"] = env_model_diagnostics(agent, partner)
        torch.save({"mbom": agent.state_dict(), "partner": partner.state_dict()}, f"{out}/seed{seed}/mbom.pt")
    else:
        log["astar_score"] = evaluate_astar(partner)["score"]                          # classical-search reference vs this run's partner
        torch.save({"agent": agent.state_dict(), "partner": partner.state_dict()}, f"{out}/seed{seed}/ppo.pt")
    json.dump(log, open(f"{out}/seed{seed}/{kind}.json", "w"))
    return seed, kind, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=C.N_ITERATIONS)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--grid-size", type=int, default=C.GRID_SIZE, help="board size N (3 = paper); also sets MBOM_GRID_SIZE")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--recip", action="store_true", help="use proactive/reciprocal rollouts (config.RECIP); use a different --out, e.g. runs_recip")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.iters, a.eval_every = 2, 30, 10
    tasks = [(s, k, a.iters, a.eval_every, a.out, a.recip) for s in range(a.seeds) for k in ("mbom", "ppo")]
    with mp.Pool(a.workers) as pool:
        for seed, kind, sec in pool.imap_unordered(run, tasks):
            print(f"finished seed {seed} {kind} in {sec:.0f}s", flush=True)