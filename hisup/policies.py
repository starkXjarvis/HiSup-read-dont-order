"""Executor policies (Tier 3). Each policy maps an observation to orders for all echelons."""
import numpy as np

class POUT:
    """Proportional order-up-to (Disney & Towill style), per echelon k:
         F_k  <- exponential smoothing of incoming orders (theta)
         S_k  =  F_k * (L+1) + safety_stock_k
         O_k  =  max(0, F_k + alpha_k * (S_k - IP_k))
       alpha=1 gives the classic order-up-to (OUT) policy.
       Guardrails: order cap and maximum change versus last order.
       Parameters can be changed at any time via set_params (used by the supervisor)."""
    def __init__(self, n=4, alpha=1.0, safety_stock=0.0, theta=0.3, lead=3,
                 init_forecast=4.0, order_cap=60.0, max_change=None):
        self.n, self.theta, self.lead = n, theta, lead
        self.alpha = np.broadcast_to(np.asarray(alpha, float), (n,)).copy()
        self.ss = np.broadcast_to(np.asarray(safety_stock, float), (n,)).copy()
        self.F = np.full(n, float(init_forecast))
        self.order_cap, self.max_change = order_cap, max_change
        self.plan_scope = "shared"
        self.plan = None   # optional planned-demand multiplier path M[t] (1 = normal) set by a supervisor

    def set_params(self, alpha=None, safety_stock=None):
        if alpha is not None:
            self.alpha = np.broadcast_to(np.asarray(alpha, float), (self.n,)).copy()
        if safety_stock is not None:
            self.ss = np.broadcast_to(np.asarray(safety_stock, float), (self.n,)).copy()

    def set_plan(self, M):
        self.plan = None if M is None else np.asarray(M, float)

    def act(self, obs):
        t = obs["t"]
        if self.plan is None:
            self.F = self.theta * obs["incoming"] + (1 - self.theta) * self.F
            base_order, S = self.F, self.F * (self.lead + 1) + self.ss
        else:
            # Planned demand: baseline estimated from SHARED customer demand (POS data, as in Long et al.'s
            # orchestrator), de-planned by M[t]. In a chain where everyone applies the plan, echelon k's demand at
            # week u is about base*M[u + k*L]; so echelon k looks k*L weeks further ahead.
            M, L = self.plan, self.lead
            Mx = lambda i: M[min(max(i, 0), len(M) - 1)]
            self.Fb = getattr(self, "Fb", float(self.F[0]))
            self.Fb = self.theta * obs["incoming"][0] / Mx(t) + (1 - self.theta) * self.Fb
            ks = range(self.n) if self.plan_scope == "shared" else [0]
            base_order = self.F.copy(); S = self.F * (L + 1) + self.ss
            self.F = self.theta * obs["incoming"] + (1 - self.theta) * self.F   # keep normal forecast for others
            base_order, S = self.F.copy(), self.F * (L + 1) + self.ss
            for k in ks:
                off = int(round(k * L * getattr(self, "offset_factor", 0.0)))
                base_order[k] = self.Fb * Mx(t + L + 1 + off)
                S[k] = self.Fb * sum(Mx(t + j + off) for j in range(1, L + 2)) + self.ss[k]
        q = np.maximum(0.0, base_order + self.alpha * (S - obs["ip"]))
        if self.max_change is not None:
            lo = np.maximum(0.0, obs["last_order"] - self.max_change)
            q = np.clip(q, lo, obs["last_order"] + self.max_change)
        return np.minimum(q, self.order_cap)

def OUT(**kw):
    return POUT(alpha=1.0, **kw)

def run_policy(env, policy, supervisor=None):
    """Run one episode. supervisor(obs, env, policy) may update policy parameters."""
    obs, done = env.reset(), False
    while not done:
        if supervisor is not None:
            supervisor(obs, env, policy)
        obs, _, done = env.step(policy.act(obs))
    return env.log
