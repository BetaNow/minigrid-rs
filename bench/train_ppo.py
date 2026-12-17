"""Train PPO on a MiniGrid environment and time where the time goes.

Runs the same training (same seed, same hyperparameters) with one of three
vector envs, so the wall-clock times can be compared:

    python  : gym.vector.SyncVectorEnv over the original MiniGrid envs
    accel   : the same SyncVectorEnv, every env passed to accelerate()
    make_vec: minigrid_rs.make_vec

Since minigrid-rs gives byte-identical observations and rewards, the three
runs see the same data and, on the CPU, end with the same network weights.
The script prints a hash of the final weights to check that.

Usage:
    python bench/train_ppo.py --env MiniGrid-DoorKey-5x5-v0 --frames 200000 --vec make_vec

Needs PyTorch. The PPO setup follows the usual MiniGrid baseline
(rl-starter-files): a small CNN on the 7x7 view, 16 envs, 128 steps per env
per update, 4 epochs, minibatches of 256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time

import gymnasium as gym
import minigrid  # noqa: F401  (registers the environments)
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, n_actions: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, (2, 2)),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            nn.Conv2d(16, 32, (2, 2)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (2, 2)),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.actor = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, n_actions))
        self.critic = nn.Sequential(nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, image: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        x = self.conv(image.permute(0, 3, 1, 2))
        return Categorical(logits=self.actor(x)), self.critic(x).squeeze(-1)


def make_envs(env_id: str, num_envs: int, vec: str) -> gym.vector.VectorEnv:
    if vec == "make_vec":
        from minigrid_rs import make_vec

        return make_vec(env_id, num_envs)

    def make() -> gym.Env:
        env = gym.make(env_id)
        if vec == "accel":
            from minigrid_rs import accelerate

            accelerate(env)
        return env

    return gym.vector.SyncVectorEnv([make] * num_envs)


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    envs = make_envs(args.env, args.num_envs, args.vec)
    model = ActorCritic(envs.single_action_space.n)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8)

    n, steps = args.num_envs, args.steps_per_update
    obs_buf = torch.zeros((steps + 1, n, 7, 7, 3))
    actions = torch.zeros((steps, n), dtype=torch.long)
    logprobs = torch.zeros((steps, n))
    values = torch.zeros((steps + 1, n))
    rewards = torch.zeros((steps, n))
    terminated = torch.zeros((steps, n))
    done = torch.zeros((steps, n))
    valid = torch.zeros((steps, n), dtype=torch.bool)

    env_time = 0.0
    start = time.perf_counter()
    obs, _ = envs.reset(seed=args.seed)
    obs_buf[0] = torch.from_numpy(obs["image"]).float()
    # NEXT_STEP autoreset: the step after an episode ends only resets that env.
    # That transition is not a real one, so it is left out of the loss.
    autoreset = np.zeros(n, dtype=bool)
    episode_return = np.zeros(n)
    curve = []
    frames = 0
    while frames < args.frames:
        finished = []
        for t in range(steps):
            with torch.no_grad():
                dist, value = model(obs_buf[t])
                action = dist.sample()
            actions[t], logprobs[t], values[t] = action, dist.log_prob(action), value
            valid[t] = torch.from_numpy(~autoreset)

            t0 = time.perf_counter()
            obs, reward, term, trunc, _ = envs.step(action.numpy())
            env_time += time.perf_counter() - t0

            obs_buf[t + 1] = torch.from_numpy(obs["image"]).float()
            rewards[t] = torch.from_numpy(reward).float()
            terminated[t] = torch.from_numpy(term).float()
            done[t] = torch.from_numpy(term | trunc).float()
            episode_return += np.where(autoreset, 0.0, reward)
            for i in np.flatnonzero(term | trunc):
                finished.append(episode_return[i])
                episode_return[i] = 0.0
            autoreset = term | trunc
        frames += steps * n

        with torch.no_grad():
            values[steps] = model(obs_buf[steps])[1]
        # GAE. values[t + 1] is the value of the observation returned by step t,
        # which is the final observation when that step ended the episode.
        advantages = torch.zeros((steps, n))
        gae = torch.zeros(n)
        for t in reversed(range(steps)):
            delta = rewards[t] + args.gamma * values[t + 1] * (1 - terminated[t]) - values[t]
            gae = delta + args.gamma * args.gae_lambda * (1 - done[t]) * gae
            gae = torch.where(valid[t], gae, torch.zeros(n))
            advantages[t] = gae
        returns = advantages + values[:steps]

        mask = valid.reshape(-1)
        b_obs = obs_buf[:steps].reshape(-1, 7, 7, 3)[mask]
        b_actions = actions.reshape(-1)[mask]
        b_logprobs = logprobs.reshape(-1)[mask]
        b_adv = advantages.reshape(-1)[mask]
        b_returns = returns.reshape(-1)[mask]
        for _ in range(args.epochs):
            order = torch.randperm(len(b_obs))
            for i in range(0, len(order), args.batch_size):
                idx = order[i : i + args.batch_size]
                dist, value = model(b_obs[idx])
                ratio = torch.exp(dist.log_prob(b_actions[idx]) - b_logprobs[idx])
                adv = b_adv[idx]
                policy_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv).mean()
                value_loss = (value - b_returns[idx]).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - args.entropy * dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        obs_buf[0] = obs_buf[steps]
        mean_return = float(np.mean(finished)) if finished else None
        curve.append((frames, mean_return))
        if args.verbose:
            print(f"{frames:>9,} frames  mean return {mean_return}")

    total = time.perf_counter() - start
    envs.close()
    weights = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters()))
    recent = [r for _, r in curve[-10:] if r is not None]
    return {
        "env": args.env,
        "vec": args.vec,
        "frames": frames,
        "total_s": total,
        "env_s": env_time,
        "learning_s": total - env_time,
        "final_mean_return": float(np.mean(recent)) if recent else None,
        "weights_sha256": weights.hexdigest()[:16],
        "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="MiniGrid-DoorKey-5x5-v0")
    parser.add_argument("--vec", choices=["python", "accel", "make_vec"], default="make_vec")
    parser.add_argument("--frames", type=int, default=200_000)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps-per-update", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument("--out", help="write the result as JSON to this file")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    result = train(args)
    summary = {k: v for k, v in result.items() if k != "curve"}
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
