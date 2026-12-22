"""Demand scenarios (S1-S5; S6 text-signal scenario added with the LLM supervisor)."""
import numpy as np

def s1_classic(T=25, **_):                       # Sterman C(4,8)
    return np.array([4.0] * 4 + [8.0] * (T - 4))

def s2_stationary(T=52, seed=0, mu=8, sd=2, **_):
    r = np.random.default_rng(seed); return np.maximum(0, np.round(r.normal(mu, sd, T)))

def s3_seasonal(T=52, seed=0, mu=8, amp=4, period=26, sd=1.5, **_):
    r = np.random.default_rng(seed); t = np.arange(T)
    return np.maximum(0, np.round(mu + amp * np.sin(2 * np.pi * t / period) + r.normal(0, sd, T)))

def s4_shock(T=52, seed=0, mu=8, sd=2, start=20, length=6, lift=0.5, **_):
    d = s2_stationary(T, seed, mu, sd); d[start:start + length] *= (1 + lift); return np.round(d)

def s5_jump(T=52, seed=0, mu=8, sigma=0.05, lam=0.08, jump_sd=0.35, **_):
    r = np.random.default_rng(seed); x = np.zeros(T); x[0] = np.log(mu)
    for t in range(1, T):
        x[t] = x[t-1] + 0.15 * (np.log(mu) - x[t-1]) + sigma * r.normal() + (r.random() < lam) * r.normal(0, jump_sd)
    return np.clip(np.round(np.exp(x)), 0, 20)

SCENARIOS = {"S1_classic": s1_classic, "S2_stationary": s2_stationary, "S3_seasonal": s3_seasonal,
             "S4_shock": s4_shock, "S5_jump": s5_jump}
