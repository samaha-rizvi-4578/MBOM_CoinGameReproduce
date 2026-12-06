# Coin Game · Model-Based Opponent Modeling (MBOM) — reproduction + visualizer

Re-implementation of the **Coin Game** experiment of *Model-Based Opponent Modeling* (Yu, Jiang, Zhang, Jiang, Lu — NeurIPS 2022),
built from the **main paper and the supplementary material** because the authors' public repository does not contain the environment code.
Every module says which equation / algorithm line / table it implements; every number is in `config.py` with its source.

> **Version note (grid-size generalisation).** The observation is now a fixed 14-number normalised-coordinate vector (was a 29-number one-hot
> for 3x3), so every checkpoint and result produced before this change is incompatible and lives in `legacy_onehot_v3/`.
> Re-run `python train.py` / `python protocol.py all` to regenerate results; the numbers quoted in the sections below are from the legacy encoding.

## Grid-size generalisation (N x N boards)

* `config.GRID_SIZE` (default 3; also `--grid-size N` or env var `MBOM_GRID_SIZE`).  Observation = 14 numbers for any N: positions/N of both players and
  the coin, coin colour one-hot, and the vectors (blue-coin), (red-coin), (blue-red) divided by N.  MLP sizes never change.
* Lookahead `k = max(k_config, ceil(N/2))` (`config.rollout_horizon`): 3x3 -> 2, 5x5 -> 3, 7x7 -> 4.
* Reciprocal rollouts (`config.RECIP`: beta, eta) are unchanged; coin owners/collectors are decoded from the predicted coordinates (`round(x*N)`).
* Extension: for N > 3 the discount is gamma = lambda = 0.9 (`config.PPO_LARGE_GRID`), because with Table 4's gamma = 0 neither the policy nor the
  longer lookahead can learn about a coin more than one step away.  N <= 3 keeps Table 4.
* Zero-shot cross-grid test: `python protocol.py zeroshot --train-grid 3 --test-grids 3 5` evaluates the 3x3-trained PPO / MBOM / MBOM+reciprocal
  agents on 5x5 with no weight update (verified bit-identical) and reports joint score and steal rates -> `results_zeroshot.txt`.
  Train on another board: `python protocol.py all --grid-size 5` (outputs in `protocol_n5/`).

## Quick start (Windows PowerShell or any shell)

```
pip install -r requirements.txt
python env.py                      # sanity check of the game (random / greedy ≈ 0, cooperative ≈ 80)
python train.py                    # 5 seeds x {PPO+PPO, MBOM+PPO}, 200 iterations  (~5 min on 2 cores)  -> runs/
python visualize.py play           # LIVE animated dashboard (press SPACE to pause)
python visualize.py all            # every figure -> figures/   (+ one dashboard frame)
python visualize.py play --save play.gif --steps 60      # animation as a file
```
`python train.py --quick` is a 30-second smoke test. `python visualize.py --help` lists all options (`--mode l0|unif|phi1|bm|mbom_M3|pro`, `--seed`, `--episode-seed`).

## What is in the game (Supp. Appendix E, Fig. 10c) — `env.py`

3×3 grid, **blue** player (the MBOM agent) and **red** player (its partner), one coin (blue or red) at a time, 150 steps.
Stepping on the coin gives the collector +1; if the coin's colour is not the collector's colour the **other** player gets −2.
In the cooperative task (Sec. 5.3) both agents learn from the **sum** of the two rewards, so grabbing every coin is worth ≈ 0 in total
(+1 for an own-colour coin, −1 for the other colour) while collecting only your own colour is worth much more.
This is the social dilemma; `python env.py` prints: random ≈ 0, greedy ≈ 0, cooperative ≈ 80.

## Paper → code map

| Paper | What it says | Code | Setting used |
|---|---|---|---|
| Sec. 3, Eq. (1) | n-agent stochastic game, opponent = joint of the others | `env.py: CoinGame` | 2 players |
| Sec. 4.1 pre-training | conditional policy π(a \| s, a_opp) trained by PPO on the **true** opponent action; buffer D of ⟨s,a,a_opp,s',r⟩ | `agents.py: MBOMAgent.policy`, `.store`; `train.py` prophetic rollouts | PPO, Table 4 |
| **Eq. (2)** | environment model Γ, loss ½‖s'−ŝ'‖² + ½‖r−r̂‖² | `agents.py: EnvironmentModel.loss`, `MBOMAgent.fit_environment_model` | MLP[64,32], 10 updates, batch 64 |
| **Eq. (3)** | level-0 opponent model by maximum likelihood | `MBOMAgent.fit_level0` | lr 1e-3, 10 updates, batch 64 |
| **Eq. (4)** (and (5)) | best response a_opp\* = argmax over candidate opponent actions of the max over uniformly sampled k-step opponent sequences of Σ γʲ r_o, simulated in Γ while the agent plays π(·\|s, ã ~ π̃_{m−1}) | `MBOMAgent.imagined_values` | k = 1, γ = 0, 4 sampled sequences |
| Algorithm 1 l.10-13 | level m = level m−1 finetuned on the best responses (recursive imagination) | `MBOMAgent.build_iops` | M = 2 (Table 4), lr 0.005, 3 updates |
| **Eq. (6)** | mixed IOP π̃_mix = Σ α_m π̃_m | `BayesianMixer.mix` | |
| **Eq. (7)** | p(m\|a_opp) ∝ π̃_m(a_opp\|s) p(m), p(m) = moving average | `BayesianMixer.update` | H = 10 |
| **Eq. (8)** + Supp. App. B | α = softer-softmax(Ψ), Ψ_m = Σ λ^{t−l} p(m\|a_l) | `BayesianMixer.alpha` | λ = 0.9, temperature 1 |
| Sec. 4.3, Thm. 2 | posterior → true opponent distribution as t grows | `visualize.py theory` | |
| Sec. 5.3, Fig. 4(b) | cooperative Coin Game: PPO and MBOM learn to cooperate | `train.py` + `visualize.py curves` | 200 iterations |
| Sec. 5.4, Table 2 | opponent-model accuracy vs performance; MBOM w/o IOPs, MBOM, MBOM-pro | modes `l0`, `mbom`, `pro` | |
| Fig. 3 | ablations: MBOM-BM (random finetuning), MBOM-φ_m, MBOM-unif | modes `bm`, `phi1`, `unif` | |
| Appendix C | effect of the number of levels M | mode `mbom_M3` | |
| Appendix B, Fig. 5-6 | evolution of α during adaptation | `visualize.py alpha` | |
| Appendix E, Table 4 | all hyper-parameters | `config.py` | |

## What each view shows

* **`play`** (animated dashboard, one decision per frame): the game (positions at the start of the step, arrows = chosen moves, outcome line);
  the opponent models (level-0 / level-1 IOP, their Bayesian mixture, the partner's *true* policy, the partner's real action ★ and the sample fed to the policy ▽);
  the mixing weights α and the posterior p(m|a_opp); the learned environment model Γ against the real game for every action the partner could take, with the imagined best response;
  and a timeline of prediction accuracy and α. Change what MBOM uses with `--mode`.
* **`curves`** — Fig. 4(b) analogue. **`ablation`** — Fig. 3 / Table 2 / App. C analogues with one dot per seed. **`alpha`** — App. B analogue.
  **`theory`** — Theorem 2 demonstrated on the trained IOPs. **`envmodel`** — how accurate Γ (Eq. 2) is.

## Results of the included run (5 seeds, 200 iterations; `results_summary.txt`)

| Execution mode | Team score (last 3 evals) | Opponent-model KL |
|---|---|---|
| PPO + PPO (baseline) | 31.9 ± 6.1 | – |
| MBOM (M=2) | 28.4 ± 13.3 | 0.181 |
| MBOM M=3 | 28.1 ± 13.3 | 0.184 |
| w/o IOPs (level-0 only) | 27.8 ± 13.2 | 0.176 |
| MBOM-φ1 (one level) | 28.6 ± 13.0 | 0.465 |
| MBOM-unif | 28.6 ± 13.5 | 0.235 |
| MBOM-BM (random finetune) | 29.1 ± 12.8 | 0.180 |
| MBOM-pro (true a_opp) | 29.0 ± 13.8 | 0 |

**Honest reading:** MBOM does *not* beat PPO here (Welch p = 0.53; seed variance dominates). Bayesian mixing predicts the partner better than
uniform mixing (KL 0.181 vs 0.235) and much better than a single level-1 model, but not better than level-0 alone; α drifts towards level 0.
Even MBOM-pro (told the true action) is no better, because in this fully observed game the best move depends on the visible state, not on the partner's action.
The learned environment model Γ predicts cells perfectly but its reward head is only marginally better than a constant predictor on-policy (MAE 0.362 vs 0.393) and worse off-policy,
because rewards are rare; the paper does not report Γ's accuracy. Report these limits instead of claiming a reproduction of the paper's gains.

## Paper protocol: opponents set, pre-training, 100-episode test (`protocol.py`)

`python protocol.py all --n-test 30 --pretrain-iters 800` (about 55 min on 2 cores) runs Appendix E's protocol: 10 PPO self-play runs -> 200/30/30
train/val/test opponents; pre-train PPO, MBOM and MBOM+reciprocal rollouts on the training set; 100 test episodes against unseen fixed and naive-learner
opponents with the environment model frozen. Outputs: `results_protocol.txt`, `figures/fig_protocol.png`, `protocol/`.
Result (30 test opponents per type, 1 pre-training seed): MBOM beats PPO (fixed 31.2 vs 28.4; naive 36.1 vs 30.5; paired p < 0.001);
reciprocal rollouts are indistinguishable from MBOM (p = 0.83 / 0.36). Reasoning-learner opponents (30 extra, `python protocol.py reasoning`) are included: MBOM 37.8 vs PPO 32.4, reciprocal 36.9. Not implemented: LOLA-DiCE, Meta-PG, Meta-MAPG.

## Assumptions and known differences from the paper (`config.ASSUMED` lists them all)

* The paper does not say how coins appear, what an "iteration" is, or the grid dynamics; my choices are A1–A12 in `config.py`.
  Consequently the **absolute score scale differs** from the paper's Fig. 4(b) (their curve ends near 15); compare shapes, not numbers.
* The MBOM agent (blue) is paired with a **PPO** partner (red). The paper trains both agents with the same method.
* LOLA-DiCE, Meta-PG and Meta-MAPG are not implemented (the paper reports that they stay near 0 here).
* Because Table 4 sets γ = 0 for the Coin Game, Eq. (4)'s value reduces to the immediate reward, so the rollout horizon *k* has no effect in this game.
* Only the Coin Game is reproduced (not Triangle Game, One-on-One or Predator-Prey).

## Files

`config.py` all parameters · `env.py` the game · `agents.py` PPO + MBOM · `train.py` training / evaluation · `visualize.py` all views · `runs/` logs and weights · `figures/` outputs
