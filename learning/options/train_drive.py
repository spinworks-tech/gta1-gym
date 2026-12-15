"""PPO for the drive_to worker (issue #8), on the vector observation of
drive_policy.features. One emulator per process (libretro cores hold
global state).

  .venv/bin/python learning/options/train_drive.py --envs 16 \
      --total-steps 5_000_000 --out runs/options/drive_ppo/run1

Writes progress.jsonl (one line per update), episodes.jsonl (one line per
episode, with the action histogram and shaping against its ceiling), and
checkpoints ckpt_<steps>.pt / final.pt for DrivePolicy.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, deque

import numpy as np
import torch
from torch.distributions import Categorical

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drive_policy import N_ACTIONS, OBS_DIM, ActorCritic  # noqa: E402


def _worker(conn, seed, kw):
  from drive_env import DriveEnv
  env = DriveEnv(seed=seed, **kw)
  obs, _ = env.reset()
  conn.send(obs)
  while True:
    a = conn.recv()
    if a is None:
      env.close()
      return
    obs, r, term, trunc, info = env.step(a)
    final, stats = None, None
    if term or trunc:
      final, stats = obs, info.get('episode_stats')
      obs, _ = env.reset()
    conn.send((obs, r, term, trunc, final, stats))


class Envs:

  def __init__(self, n, seed, kw):
    ctx = mp.get_context('spawn')
    self.conns, self.procs = [], []
    for i in range(n):
      a, b = ctx.Pipe()
      p = ctx.Process(target=_worker, args=(b, seed + i, kw), daemon=True)
      p.start()
      self.conns.append(a)
      self.procs.append(p)
    self.obs = np.stack([c.recv() for c in self.conns])

  def step(self, actions):
    for c, a in zip(self.conns, actions):
      c.send(int(a))
    out = [c.recv() for c in self.conns]
    obs = np.stack([o[0] for o in out])
    rew = np.array([o[1] for o in out], np.float32)
    term = np.array([o[2] for o in out])
    trunc = np.array([o[3] for o in out])
    return obs, rew, term, trunc, [o[4] for o in out], [o[5] for o in out]

  def close(self):
    for c in self.conns:
      c.send(None)
    for p in self.procs:
      p.join(timeout=10)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--envs', type=int, default=16)
  ap.add_argument('--total-steps', type=int, default=5_000_000)
  ap.add_argument('--rollout', type=int, default=256)
  ap.add_argument('--minibatches', type=int, default=4)
  ap.add_argument('--epochs', type=int, default=4)
  ap.add_argument('--lr', type=float, default=3e-4)
  ap.add_argument('--gamma', type=float, default=0.99)
  ap.add_argument('--gae-lambda', type=float, default=0.95)
  ap.add_argument('--clip', type=float, default=0.2)
  ap.add_argument('--ent-coef', type=float, default=0.005)
  ap.add_argument('--vf-coef', type=float, default=0.5)
  ap.add_argument('--max-grad-norm', type=float, default=0.5)
  ap.add_argument('--sticky', type=float, default=0.1)
  ap.add_argument('--max-steps', type=int, default=2000)
  ap.add_argument('--route-frac', type=float, default=0.0,
                  help='share of routes to the job-1 garage approach point')
  ap.add_argument('--wanted-penalty', type=float, default=1.0)
  ap.add_argument('--follow-penalty', type=float, default=0.0,
                  help='per unit of closing speed on a police car ahead in '
                  'the follow zone (drive_env.closing_on_police)')
  ap.add_argument('--seed', type=int, default=1)
  ap.add_argument('--save-every', type=int, default=50, help='updates')
  ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
  ap.add_argument('--out', required=True)
  args = ap.parse_args()
  os.makedirs(args.out, exist_ok=True)
  with open(os.path.join(args.out, 'config.json'), 'w') as fh:
    json.dump(vars(args), fh, indent=1)
  torch.manual_seed(args.seed)
  np.random.seed(args.seed)
  dev = torch.device(args.device)
  net_kw = dict(obs_dim=OBS_DIM, n_actions=N_ACTIONS)
  net = ActorCritic(**net_kw).to(dev)
  opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)

  envs = Envs(args.envs, args.seed * 1000, dict(
      sticky=args.sticky, max_steps=args.max_steps, route_frac=args.route_frac,
      wanted_penalty=args.wanted_penalty, follow_penalty=args.follow_penalty))
  E, T = args.envs, args.rollout
  obs_b = torch.zeros(T, E, OBS_DIM, device=dev)
  act_b = torch.zeros(T, E, dtype=torch.long, device=dev)
  logp_b = torch.zeros(T, E, device=dev)
  rew_b = torch.zeros(T, E, device=dev)
  done_b = torch.zeros(T, E, device=dev)
  val_b = torch.zeros(T, E, device=dev)
  obs = torch.as_tensor(envs.obs, device=dev)
  updates = args.total_steps // (E * T)
  recent = deque(maxlen=100)
  steps, t0 = 0, time.time()
  prog = open(os.path.join(args.out, 'progress.jsonl'), 'a')
  epis = open(os.path.join(args.out, 'episodes.jsonl'), 'a')

  def save(name):
    torch.save(dict(model=net.state_dict(), net_kw=net_kw, steps=steps,
                    args=vars(args)), os.path.join(args.out, name))

  for u in range(1, updates + 1):
    for g in opt.param_groups:
      g['lr'] = args.lr * (1.0 - (u - 1) / updates)
    for t in range(T):
      with torch.no_grad():
        logits = net.logits(obs)
        dist = Categorical(logits=logits)
        a = dist.sample()
        val_b[t] = net.value(obs)
      obs_b[t], act_b[t], logp_b[t] = obs, a, dist.log_prob(a)
      nobs, rew, term, trunc, finals, stats = envs.step(a.cpu().numpy())
      # Truncation is not failure: bootstrap from the final observation.
      for i in np.flatnonzero(trunc & ~term):
        with torch.no_grad():
          v = net.value(torch.as_tensor(finals[i], device=dev)[None])[0]
        rew[i] += args.gamma * float(v)
      rew_b[t] = torch.as_tensor(rew, device=dev)
      done_b[t] = torch.as_tensor(term | trunc, device=dev, dtype=torch.float32)
      obs = torch.as_tensor(nobs, device=dev)
      steps += E
      for s in stats:
        if s:
          s['steps'] = steps
          epis.write(json.dumps(s) + '\n')
          recent.append(s)
    with torch.no_grad():
      nxt = net.value(obs)
      adv = torch.zeros_like(rew_b)
      last = torch.zeros(E, device=dev)
      for t in reversed(range(T)):
        nv = nxt if t == T - 1 else val_b[t + 1]
        nonterm = 1.0 - done_b[t]
        delta = rew_b[t] + args.gamma * nv * nonterm - val_b[t]
        last = delta + args.gamma * args.gae_lambda * nonterm * last
        adv[t] = last
      ret = adv + val_b
    b_obs, b_act = obs_b.reshape(-1, OBS_DIM), act_b.reshape(-1)
    b_logp, b_adv, b_ret = logp_b.reshape(-1), adv.reshape(-1), ret.reshape(-1)
    n = E * T
    mb = n // args.minibatches
    clipfracs, ents = [], []
    for _ in range(args.epochs):
      perm = torch.randperm(n, device=dev)
      for k in range(0, n, mb):
        idx = perm[k:k + mb]
        dist = Categorical(logits=net.logits(b_obs[idx]))
        newlogp = dist.log_prob(b_act[idx])
        ratio = (newlogp - b_logp[idx]).exp()
        madv = b_adv[idx]
        madv = (madv - madv.mean()) / (madv.std() + 1e-8)
        pg = torch.max(-madv * ratio,
                       -madv * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
        vloss = 0.5 * (net.value(b_obs[idx]) - b_ret[idx]).pow(2).mean()
        ent = dist.entropy().mean()
        loss = pg + args.vf_coef * vloss - args.ent_coef * ent
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
        opt.step()
        clipfracs.append(((ratio - 1).abs() > args.clip).float().mean().item())
        ents.append(ent.item())
    row = dict(update=u, steps=steps, sps=round(steps / (time.time() - t0)),
               entropy=round(float(np.mean(ents)), 3),
               clipfrac=round(float(np.mean(clipfracs)), 3),
               vloss=round(float(vloss), 3))
    if recent:
      r = list(recent)
      L = sum(s['length'] for s in r)
      acts = np.sum([s['acts'] for s in r], 0)
      row.update(
          episodes=len(r), ep_len=round(L / len(r)),
          dests_per_1k=round(1000 * sum(s['dests'] for s in r) / L, 2),
          legs_per_1k=round(1000 * sum(s['legs_ok'] for s in r) / L, 1),
          units_per_step=round(sum(s['driven'] for s in r) / L, 2),
          shaping_vs_ceiling=round(sum(s['shaping'] for s in r)
                                   / max(sum(s['ceiling'] for s in r), 1e-9), 3),
          wanted_per_1k=round(1000 * sum(s['wanted_gained'] for s in r) / L, 2),
          follow_per_1k=round(1000 * sum(s.get('follow_cost', 0) for s in r) / L, 2),
          ends=dict(Counter(s['end'] for s in r)),
          acts=[round(float(x), 3) for x in acts / acts.sum()])
    prog.write(json.dumps(row) + '\n')
    prog.flush()
    epis.flush()
    print(json.dumps(row), flush=True)
    if u % args.save_every == 0:
      save(f'ckpt_{steps}.pt')
  save('final.pt')
  envs.close()


if __name__ == '__main__':
  main()
