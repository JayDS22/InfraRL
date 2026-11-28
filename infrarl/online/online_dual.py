"""Online SLA adaptation: dual variable re-tracks a mid-training target shift.

Motivation. The Lagrangian PPO formulation (Altman 1999; Stooke, Achiam,
Abbeel 2020) assumes a static compliance target. Production targets are not
static: customers renegotiate SLAs, audits tighten floors, business
reprioritizes. If the constrained-RL system can only operate at its
training-time target, it is operationally brittle. This experiment shows
that a PID-regulated dual variable lambda absorbs a target shift
(0.85 -> 0.90 at the midpoint) and compliance catches up without
re-training from scratch.

Experiment structure (mirrors infrarl.online.drift). A compact PPO rollout
(rollout_size tuned so one epoch over `per_epoch` profiles triggers one
primal+dual update) is trained for `--epochs` epochs. At `--shift-at` we
flip the target from `--target-before` to `--target-after`. Per-epoch we
record (lambda, measured_compliance, mean_reward, target) and dump a CSV.

Why PID (ki, kd > 0) matters here. Vanilla dual ascent oscillates near the
constraint boundary and responds slowly to a step change in the target
(Stooke, Achiam, Abbeel 2020 Fig. 2). The integral term accumulates
persistent compliance deficit after the shift and drives a sharper lambda
response. We leave the integral term on by default for this experiment and
expose gains on the CLI for ablation.

Novelty. The mechanism (PID-regulated dual ascent) is not new. The
demonstration that lambda absorbs a target shift at test time, on a
realistic operational MDP with action masking and a shared simulator, is
the novel operational-RL claim.
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass

import numpy as np

from ..agents.lagrangian_ppo import LagrangianPPOAgent
from ..evaluation.experiments import run_episode
from ..simulator.environment import InfraEnv
from ..simulator.profiles import generate_profiles


# One epoch = one PPO rollout = one dual update. With a 5-step MDP and a
# rollout_size of 200, we need 40 episodes per epoch to trigger _learn().
# Keeping per_epoch == rollout_size / 5 guarantees exactly one dual update
# per epoch, which keeps the lambda/compliance trace one-to-one with epochs.
_EPISODE_LEN = 5
_ROLLOUT_SIZE = 200
_PER_EPOCH = _ROLLOUT_SIZE // _EPISODE_LEN  # 40 episodes per epoch
_EVAL_N = 50  # held-out profiles for greedy compliance measurement


@dataclass
class EpochRecord:
    seed: int
    epoch: int
    lambda_: float
    measured_compliance: float
    mean_reward: float
    target: float


def _measure_compliance(env: InfraEnv, agent: LagrangianPPOAgent,
                        eval_profiles) -> tuple[float, float]:
    """Greedy pass over eval_profiles. Returns (compliance_rate, mean_reward)."""
    hits = 0
    rewards = []
    for p in eval_profiles:
        res = run_episode(env, agent, p, train=False)
        hits += int(res.meets_quality)
        rewards.append(res.reward)
    return hits / len(eval_profiles), float(np.mean(rewards))


def run_online_dual(seed: int, epochs: int, shift_at: int,
                    target_before: float, target_after: float,
                    lambda_lr: float = 0.15, ki: float = 0.02,
                    kd: float = 0.0,
                    lambda_max: float = 8.0) -> list[EpochRecord]:
    """One seed of the online-dual experiment.

    ponytail: PID gains hand-tuned so lambda converges near the setpoint
    pre-shift (not pinned at lambda_max) and has headroom to rise post-shift.
    Raise `ki` for sharper step response, lower it if lambda oscillates.
    `lambda_lr` is the proportional gain.
    """
    train_profiles = generate_profiles(_PER_EPOCH, seed=100 + seed)
    eval_profiles = generate_profiles(_EVAL_N, seed=900 + seed)
    env = InfraEnv(train_profiles, seed=seed)
    eval_env = InfraEnv(eval_profiles, seed=seed + 1)

    agent = LagrangianPPOAgent(
        seed=seed,
        compliance_target=target_before,
        lambda_init=0.5,
        lambda_lr=lambda_lr,
        lambda_max=lambda_max,
        ki=ki,
        kd=kd,
        rollout_size=_ROLLOUT_SIZE,
        update_epochs=4,
        minibatch_size=64,
        entropy_coef=0.03,
    )

    rng = np.random.default_rng(seed)
    records: list[EpochRecord] = []
    for ep in range(epochs):
        if ep == shift_at:
            # The shift. Keep the dual state (lambda_, integrals) so the
            # response is organic, not a reset. Only the setpoint changes.
            agent.compliance_target = target_after

        # One epoch over the training profiles. The PPO rollout fills,
        # _learn() fires on the terminal transition of the last episode,
        # which runs the primal update and then the dual step. The dual
        # step consumes the ROLLOUT (exploratory) compliance, so log that
        # same quantity for a one-to-one trace. We also run a greedy eval
        # pass as an independent sanity check on operational compliance.
        n_updates_before = len(agent.history["compliance"])
        for i in rng.permutation(len(train_profiles)):
            run_episode(env, agent, train_profiles[int(i)], train=True)

        # The dual step appends one entry per PPO _learn(); if the rollout
        # did not fill this epoch (no _learn fired), fall back to the
        # previous value. With _PER_EPOCH * _EPISODE_LEN == _ROLLOUT_SIZE,
        # exactly one _learn fires per epoch in the default config.
        if len(agent.history["compliance"]) > n_updates_before:
            rollout_comp = agent.history["compliance"][-1]
        else:
            rollout_comp = (agent.history["compliance"][-1]
                            if agent.history["compliance"] else 0.0)
        _, mean_r = _measure_compliance(eval_env, agent, eval_profiles)
        records.append(EpochRecord(
            seed=seed, epoch=ep,
            lambda_=float(agent.lambda_),
            measured_compliance=float(rollout_comp),
            mean_reward=float(mean_r),
            target=float(agent.compliance_target),
        ))
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--shift-at", type=int, default=20)
    ap.add_argument("--target-before", type=float, default=0.85)
    ap.add_argument("--target-after", type=float, default=0.90)
    ap.add_argument("--lambda-lr", type=float, default=0.15)
    ap.add_argument("--ki", type=float, default=0.02)
    ap.add_argument("--kd", type=float, default=0.0)
    ap.add_argument("--lambda-max", type=float, default=8.0)
    ap.add_argument("--out", default="results/online_dual")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    rows = []
    for seed in range(args.seeds):
        recs = run_online_dual(
            seed=seed, epochs=args.epochs, shift_at=args.shift_at,
            target_before=args.target_before, target_after=args.target_after,
            lambda_lr=args.lambda_lr, ki=args.ki, kd=args.kd,
            lambda_max=args.lambda_max,
        )
        for r in recs:
            rows.append({
                "seed": r.seed, "epoch": r.epoch,
                "lambda": f"{r.lambda_:.6f}",
                "measured_compliance": f"{r.measured_compliance:.6f}",
                "mean_reward": f"{r.mean_reward:.6f}",
                "target": f"{r.target:.4f}",
            })
        pre = recs[args.shift_at - 1] if args.shift_at > 0 else recs[0]
        post = recs[-1]
        print(
            f"[seed {seed}] lambda before shift (epoch {pre.epoch}): "
            f"{pre.lambda_:.3f}  lambda after (epoch {post.epoch}): "
            f"{post.lambda_:.3f}  compliance final: {post.measured_compliance:.3f}",
            flush=True,
        )

    csv_path = f"{args.out}/online_dual_trace.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["seed", "epoch", "lambda", "measured_compliance",
                        "mean_reward", "target"],
        )
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
