"""Alternative Tier-3 executor: echelon POUT with planned (advance-information) demand.

Clark-Scarf / Gallego-Ozer style: stage k controls its ECHELON inventory position
    EIP_k = on hand at stages 0..k + shipments in transit to stages 0..k + orders in transit from k
            + what k's supplier still owes k - customer backlog at the retailer.
Target S_k(t) = planned demand over the echelon lead time + review period + ss_k, where planned demand
    = base level (exp. smoothing of de-planned POS demand) x plan multiplier M[t+j]  (MMFE-style forecast update).
Order O_k = max(0, F_k + alpha * (S_k - EIP_k)),  F_k = planned demand in the week k's order will be needed.
alpha = 1 gives the echelon base-stock policy; alpha < 1 smooths (echelon POUT)."""
import numpy as np

class EchelonPOUT:
    def __init__(self, n=4, alpha=1.0, safety_stock=0.0, theta=0.3, stage_lead=3, init_forecast=8.0,
                 order_cap=60.0, ss_shape="sqrt"):
        self.n, self.alpha, self.theta, self.Ls = n, float(alpha), theta, stage_lead
        k = np.arange(n) + 1
        self.ss = float(safety_stock) * (np.sqrt(k) if ss_shape == "sqrt" else k / k)
        self.Fb, self.order_cap, self.plan = float(init_forecast), order_cap, None
        self.alpha_vec = None
    def set_params(self, alpha=None, safety_stock=None): pass
    def set_plan(self, M): self.plan = None if M is None else np.asarray(M, float)
    def _M(self, i):
        if self.plan is None: return 1.0
        return self.plan[min(max(i, 0), len(self.plan) - 1)]
    @staticmethod
    def echelon_ip(env):
        n, eip, cum = env.n, np.zeros(env.n), 0.0
        for k in range(n):
            cum += env.inv[k] + sum(env.ship_pipe[k])
            eip[k] = cum - env.backlog[0] + sum(env.order_pipe[k]) + (env.backlog[k + 1] if k < n - 1 else 0.0)
        return eip
    def act(self, obs, env):
        t = obs["t"]
        self.Fb = self.theta * obs["incoming"][0] / self._M(t) + (1 - self.theta) * self.Fb
        eip, q = self.echelon_ip(env), np.zeros(self.n)
        for k in range(self.n):
            L = self.Ls * (k + 1)                      # echelon lead time (order + shipping, all stages up to k)
            S = self.Fb * sum(self._M(t + j) for j in range(1, L + 2)) + self.ss[k]
            F = self.Fb * self._M(t + L + 1)
            q[k] = max(0.0, F + self.alpha * (S - eip[k]))
        return np.minimum(q, self.order_cap)

def run_echelon(env, policy, supervisor=None):
    obs, done = env.reset(), False
    while not done:
        if supervisor is not None: supervisor(obs, env, policy)
        obs, _, done = env.step(policy.act(obs, env))
    return env.log
