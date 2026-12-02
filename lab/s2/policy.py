"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on estimated arrival rate plus backlog drain over 2 intervals, with cold-start hysteresis."""
    prev_w = mem.get("prev_w", 0)
    prev_t = mem.get("prev_t", obs.t)
    dt = max(1.0, obs.t - prev_t)
    busy = 1.0 if obs.waiting > 0 else min(1.0, obs.cpu / 0.15)
    served_rps = obs.ready * obs.capacity * busy
    dq_dt = (obs.waiting - prev_w) / dt if obs.t > prev_t else 0.0
    arrival_rps = max(0.0, served_rps + dq_dt)
    mem["prev_w"] = obs.waiting
    mem["prev_t"] = obs.t

    drain_horizon = 2.0 * DECIDE_EVERY
    steady_workers = arrival_rps / (obs.capacity * 0.85)
    backlog_workers = obs.waiting / (obs.capacity * drain_horizon)
    desired = max(1, math.ceil(steady_workers + backlog_workers))

    window = max(25.0, 0.75 * obs.cold_s)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    current = obs.ready + obs.starting
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
