"""PPO and MBOM  (Yu et al., NeurIPS 2022) for the Coin Game.  Every block says which equation / algorithm line it is.

MBOM = conditional policy  pi(a | s, a_opp)            trained with PPO on the TRUE opponent action ("prophetic")
     + environment model   Gamma(s, a, a_opp) -> s', r  Eq. (2)
     + level-0 opponent    pi_0(a_opp | s; phi_0)       Eq. (3)
     + recursive imagination -> level-m opponents       Eq. (4)/(5), Algorithm 1 lines 10-13
     + Bayesian mixing of the levels                    Eq. (6), (7), (8), Algorithm 1 lines 14-15
At execution the real opponent action is unknown, so the policy is fed a sample from the MIXED opponent model.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import config as C
from env import OBS_DIM, BLUE_POS, RED_POS, COIN_POS, COIN_COLOR, BLUE, RED   # observation layout: see env.py

N_ACT = C.N_ACTIONS
onehot = lambda a: F.one_hot(a, N_ACT).float()


def mlp(i, o, hidden):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]; d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


# =====================================================================================================================
# PPO  (the baseline, and the learning rule of MBOM's conditional policy)           [Supp Table 4, PPO rows]
# =====================================================================================================================
class PPOAgent:
    def __init__(self, in_dim=OBS_DIM, grid_size=None):
        c = C.PPO
        self.gamma, self.lam = C.ppo_discount(grid_size)        # Table 4 (0, 0) on 3 x 3; config.PPO_LARGE_GRID on larger boards
        self.pi, self.v = mlp(in_dim, N_ACT, c["hidden"]), mlp(in_dim, 1, c["hidden"])
        self.opt = torch.optim.Adam(list(self.pi.parameters()) + list(self.v.parameters()), lr=c["lr"])

    @torch.no_grad()
    def act(self, x):
        d = torch.distributions.Categorical(logits=self.pi(x))
        a = d.sample()
        return a, d.log_prob(a)

    @torch.no_grad()
    def probs(self, x):
        return F.softmax(self.pi(x), -1)

    def update(self, X, A, LP, R):
        """One PPO update from an on-policy batch.  X (T,B,d); A, LP, R (T,B).  GAE with Table 4's gamma = lambda = 0,
        which makes the advantage simply  r - V(s)."""
        c, (T, B) = C.PPO, A.shape
        with torch.no_grad():
            V = self.v(X).squeeze(-1)
        adv, last = torch.zeros(T, B), torch.zeros(B)
        for t in reversed(range(T)):
            nv = V[t + 1] if t < T - 1 else torch.zeros(B)
            last = R[t] + self.gamma * nv - V[t] + self.gamma * self.lam * last
            adv[t] = last
        ret = (adv + V).reshape(-1)
        X, A, LP, adv = X.reshape(T * B, -1), A.reshape(-1), LP.reshape(-1), adv.reshape(-1)
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(c["n_updates"]):
            d = torch.distributions.Categorical(logits=self.pi(X))
            ratio = torch.exp(d.log_prob(A) - LP)
            policy_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - c["clip"], 1 + c["clip"]) * adv).mean()
            loss = policy_loss + 0.5 * ((self.v(X).squeeze(-1) - ret) ** 2).mean() - C.ENTROPY_COEF * d.entropy().mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step()

    def state_dict(self):
        return {"pi": self.pi.state_dict(), "v": self.v.state_dict()}

    def load_state_dict(self, s):
        self.pi.load_state_dict(s["pi"]); self.v.load_state_dict(s["v"])


# =====================================================================================================================
# Environment model  Gamma(s, a, a_opp) -> (s', r)                                                  [Paper Eq. (2)]
# =====================================================================================================================
class EnvironmentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(OBS_DIM + 2 * N_ACT, OBS_DIM + 1, C.OPPONENT_MODEL["hidden"])     # A7

    def forward(self, s, a, ao):
        out = self.net(torch.cat([s, onehot(a), onehot(ao)], -1))
        return s + out[:, :-1], out[:, -1]        # predicted next observation (residual) and predicted (team) reward

    def loss(self, s, a, ao, s2, r):
        """Eq. (2):  E[ 1/2 ||s' - s_hat'||^2 + 1/2 ||r - r_hat||^2 ]"""
        s2_hat, r_hat = self(s, a, ao)
        return 0.5 * ((s2 - s2_hat) ** 2).sum(-1).mean() + 0.5 * ((r - r_hat) ** 2).mean()


# =====================================================================================================================
# Bayesian mixing                                                                                [Paper Eq. (6)-(8)]
# =====================================================================================================================
class BayesianMixer:
    """Non-parametric mixer over L imagined opponent policies, run for `batch` independent games.

    Eq. (7)  p(m | a_o) = pi_m(a_o|s) p(m) / sum_i pi_i(a_o|s) p(i)        with p(m) = moving average of p(m | a_o) over H steps
    Psi_m    = sum_{l=t-H}^{t-1} lambda^(t-l) p(m | a_o_l)                  decayed moving average   [Supp Appendix B]
    Eq. (8)  alpha = softer-softmax(Psi)  =  softmax(Psi / T)
    Eq. (6)  pi_mix(.|s) = sum_m alpha_m pi_m(.|s)                          -> see `mix`
    kind='uniform' keeps alpha = 1/L (the MBOM-unif ablation); alpha starts uniform in both cases (Algorithm 1 line 3).
    """
    def __init__(self, n_levels, batch, kind="bayes"):
        c = C.IOP
        self.L, self.kind, self.T = n_levels, kind, c["softmax_temperature"]
        self.H = c["psi_horizon"]
        self.hist = torch.full((batch, self.H, n_levels), 1.0 / n_levels)           # last H posteriors p(m | a_o)
        self.decay = c["psi_decay"] ** torch.arange(self.H, 0, -1).float()           # lambda^(t-l): newest weighs most

    def alpha(self):
        if self.L == 1:
            return torch.ones(len(self.hist), 1)
        if self.kind == "uniform":
            return torch.full((len(self.hist), self.L), 1.0 / self.L)
        psi = (self.hist * self.decay[None, :, None]).sum(1)
        return F.softmax(psi / self.T, -1)

    def mix(self, probs):
        """Eq. (6).  probs: (B, L, A) action distributions of the L IOPs -> (B, A)."""
        return (self.alpha()[:, :, None] * probs).sum(1)

    def update(self, probs, a_real):
        """Observe the opponent's REAL action; returns the posterior p(m | a_o) of this step (Eq. 7)."""
        prior = self.hist.mean(1)
        post = probs[torch.arange(len(a_real)), :, a_real] * prior
        post = post / post.sum(-1, keepdim=True).clamp_min(1e-8)
        self.hist = torch.cat([self.hist[:, 1:], post[:, None]], 1)
        return post


# =====================================================================================================================
# MBOM
# =====================================================================================================================
class MBOMAgent:
    def __init__(self, recip_beta=None, recip_eta=None, grid_size=None):
        self.grid_size = C.GRID_SIZE if grid_size is None else int(grid_size)   # N: decodes coordinates, sets k and gamma
        R = C.RECIP                                                   # proactive / reciprocal rollout shaping (extension)
        self.recip_beta = (R["recip_beta"] if R["enabled"] else 0.0) if recip_beta is None else recip_beta
        self.recip_eta = (R["recip_eta"] if R["enabled"] else 0.0) if recip_eta is None else recip_eta
        self.policy = PPOAgent(OBS_DIM + N_ACT, self.grid_size)       # pi(a | s, a_opp; theta)
        self.env_model = EnvironmentModel()                           # Gamma(.; zeta)
        h = C.OPPONENT_MODEL["hidden"]
        self.iops = [mlp(OBS_DIM, N_ACT, h) for _ in range(C.MAX_LEVELS)]    # pi_m(. | s; phi_m), m = 0 .. MAX_LEVELS-1
        self.iop_bm = mlp(OBS_DIM, N_ACT, h)                          # ablation MBOM-BM (random-action finetuning)
        self.opt_env = torch.optim.Adam(self.env_model.parameters(), lr=C.OPPONENT_MODEL["lr"])
        self.opt_l0 = torch.optim.Adam(self.iops[0].parameters(), lr=C.OPPONENT_MODEL["lr"])
        self.buf = {k: None for k in ("s", "a", "ao", "s2", "r")}     # experience buffer D of <s, a, a_o, s', r>

    def set_grid(self, n):
        """Re-target the agent to an N x N board WITHOUT touching any network weight (zero-shot transfer): only the constants that
        depend on N change - the coordinate decoding in collection_events, the lookahead k and the discount."""
        self.grid_size = int(n)
        self.policy.gamma, self.policy.lam = C.ppo_discount(n)

    # ---- experience buffer D ----------------------------------------------------------------------------------
    def store(self, s, a, ao, s2, r):
        for k, x in zip(self.buf, (s, a, ao, s2, r)):
            self.buf[k] = x if self.buf[k] is None else torch.cat([self.buf[k], x])[-C.REPLAY_CAPACITY:]

    def _batch(self):
        i = torch.randint(0, len(self.buf["s"]), (C.OPPONENT_MODEL["batch_size"],))
        return {k: v[i] for k, v in self.buf.items()}

    # ---- Algorithm 1 line 5 / line 9: learn Gamma (Eq. 2) and finetune the level-0 IOP (Eq. 3) ---------------------
    def fit_environment_model(self):
        for _ in range(C.OPPONENT_MODEL["n_updates"]):
            b = self._batch()
            loss = self.env_model.loss(b["s"], b["a"], b["ao"], b["s2"], b["r"])
            self.opt_env.zero_grad(); loss.backward(); self.opt_env.step()

    def fit_level0(self):
        """Eq. (3): maximum likelihood of the opponent's real actions  max E log pi_0(a_o | s; phi_0)."""
        for _ in range(C.OPPONENT_MODEL["n_updates"]):
            b = self._batch()
            loss = F.cross_entropy(self.iops[0](b["s"]), b["ao"])
            self.opt_l0.zero_grad(); loss.backward(); self.opt_l0.step()

    # ---- Eq. (4)/(5): rollout value of every candidate opponent action ------------------------------------------
    @staticmethod
    def collection_events(s, s2_hat, n):
        """Who collected the coin in an IMAGINED transition, read off Gamma's prediction (agent = blue, opponent = red).
        Observations hold coordinates / N, so cells are decoded as round(coordinate * N).  The coin cell/colour are taken from s, the
        players' next cells from Gamma's predicted s'.  A tie (both on the coin) is ambiguous in the real game (A3: random winner) and
        counts as nobody collecting.  Returns 3 bool tensors: steal (opponent collects the AGENT's colour), opp_own (opponent
        collects ITS colour), agent_own (agent collects its colour)."""
        cell = lambda x, sl: torch.round(x[:, sl] * n)
        coin_cell, coin_col = cell(s, COIN_POS), s[:, COIN_COLOR].argmax(-1)
        agent_on = (cell(s2_hat, BLUE_POS) == coin_cell).all(-1)
        opp_on = (cell(s2_hat, RED_POS) == coin_cell).all(-1)
        opp_got, agent_got = opp_on & ~agent_on, agent_on & ~opp_on
        return opp_got & (coin_col == BLUE), opp_got & (coin_col == RED), agent_got & (coin_col == BLUE)

    # ---- Eq. (4)/(5) with proactive / reciprocal shaping --------------------------------------------------------
    @torch.no_grad()
    def imagined_values(self, S, prev_iop):
        """For each state and each candidate opponent action a_o_t:
             value(a_o_t) = max over sampled opponent-action sequences a_o_{t+1..t+k} ~ Unif of  sum_j gamma^j r^o_rollout_{t+j}
        simulated entirely inside the learned model Gamma, while the agent plays pi(. | s, a_o~ ~ pi_{m-1}(. | s)).
        Fully cooperative game: r^o = r (team reward), so Gamma's reward prediction is used directly, then shaped (IMAGINATION ONLY):
             r^o_rollout = r^o - beta  * [opponent steals the agent's coin]                         (deterrence)
                                + eta  * [mutual colour adherence]                                   (cooperation incentive)
        Real environment rewards and PPO targets are never touched; beta = eta = 0 gives the original Eq. (4)."""
        k, gamma = C.rollout_horizon(self.grid_size), self.policy.gamma     # distance-adaptive k = max(k_config, ceil(N/2))
        beta, eta, mode = self.recip_beta, self.recip_eta, C.RECIP["eta_mode"]
        n, values = len(S), torch.zeros(len(S), N_ACT)
        for b0 in range(N_ACT):
            best = torch.full((n,), -1e9)
            for _ in range(C.N_ROLLOUT_SEQUENCES if k > 0 else 1):
                s, ret = S, torch.zeros(n)
                opp_ok = agent_ok = torch.zeros(n, dtype=torch.bool)             # trajectory-level adherence flags
                for j in range(k + 1):
                    belief = torch.distributions.Categorical(logits=prev_iop(s)).sample()         # agent's belief about a_o
                    a = torch.distributions.Categorical(logits=self.policy.pi(torch.cat([s, onehot(belief)], -1))).sample()
                    ao = torch.full((n,), b0) if j == 0 else torch.randint(0, N_ACT, (n,))
                    s_next, r = self.env_model(s, a, ao)
                    if beta or eta:
                        steal, opp_own, agent_own = self.collection_events(s, s_next, self.grid_size)
                        r = r - beta * steal.float()                                            # deterrence penalty
                        if mode == "step":
                            bonus = opp_own & ~steal
                        else:                                                                   # fires once, when both flags become true
                            was_both = opp_ok & agent_ok
                            opp_ok, agent_ok = opp_ok | opp_own, agent_ok | agent_own
                            bonus = (opp_ok & agent_ok) & ~was_both
                        r = r + eta * bonus.float()
                    s = s_next
                    ret = ret + (gamma ** j) * r
                if C.USE_VALUE_BOOTSTRAP:                                                          # Eq. (5)
                    ret = ret + gamma ** (k + 1) * self.policy.v(torch.cat([s, onehot(belief)], -1)).squeeze(-1)
                best = torch.maximum(best, ret)
            values[:, b0] = best
        return values

    # ---- Algorithm 1 lines 10-13: recursive imagination -------------------------------------------------------
    def build_iops(self, S):
        """level m = level m-1 finetuned (by maximum likelihood, Eq. 3 form) on the imagined best responses a_o* = argmax Eq. (4)."""
        for m in range(1, C.MAX_LEVELS):
            prev = self.iops[m - 1]
            target = (self.imagined_values(S, prev) + 1e-4 * torch.randn(len(S), N_ACT)).argmax(1)   # ties broken at random
            self.iops[m].load_state_dict(prev.state_dict())
            self._finetune(self.iops[m], S, target)
        # ablation MBOM-BM: same finetuning, but on random actions instead of best responses
        self.iop_bm.load_state_dict(self.iops[0].state_dict())
        self._finetune(self.iop_bm, S, torch.randint(0, N_ACT, (len(S),)))

    @staticmethod
    def _finetune(net, S, target):
        opt = torch.optim.Adam(net.parameters(), lr=C.IOP["lr"])
        for _ in range(C.IOP["n_updates"]):
            loss = F.cross_entropy(net(S), target)
            opt.zero_grad(); loss.backward(); opt.step()

    @torch.no_grad()
    def iop_probs(self, o, which="br"):
        nets = self.iops if which == "br" else [self.iops[0], self.iop_bm]
        return torch.stack([F.softmax(n(o), -1) for n in nets], 1)        # (B, L, A)

    # ---- (de)serialisation ------------------------------------------------------------------------------------
    def state_dict(self):
        return {"policy": self.policy.state_dict(), "env_model": self.env_model.state_dict(),
                "iops": [n.state_dict() for n in self.iops], "iop_bm": self.iop_bm.state_dict()}

    def load_state_dict(self, s):
        self.policy.load_state_dict(s["policy"]); self.env_model.load_state_dict(s["env_model"])
        for n, st in zip(self.iops, s["iops"]):
            n.load_state_dict(st)
        self.iop_bm.load_state_dict(s["iop_bm"])
