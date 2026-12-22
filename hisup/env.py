"""4-echelon serial beer game (retailer=0, wholesaler=1, distributor=2, factory=3).

Parameters follow Long et al. (2026, Appendix B.2): holding 0.5, backorder 1.0 per case-week,
order lead time 1 week, shipping lead time 2 weeks. Factory orders go to an unlimited
production source and arrive after order_lead + ship_lead weeks.
Initial state follows the classic game: 12 cases on hand, pipelines filled with 4.
"""
import numpy as np

class BeerGame:
    def __init__(self, demand, n=4, h=0.5, b=1.0, order_lead=1, ship_lead=2,
                 init_inv=12, init_flow=4):
        self.D = np.asarray(demand, dtype=float)
        self.T, self.n, self.h, self.b = len(self.D), n, h, b
        self.Lo, self.Ls = order_lead, ship_lead
        self.init_inv, self.init_flow = init_inv, init_flow
        self.reset()

    # ---------------------------------------------------------------
    def reset(self):
        n, f = self.n, self.init_flow
        self.t = 0
        self.inv = np.full(n, float(self.init_inv))       # on hand
        self.backlog = np.zeros(n)                          # owed downstream
        self.ship_pipe = [[float(f)] * self.Ls for _ in range(n)]   # arriving shipments to k
        self.order_pipe = [[float(f)] * self.Lo for _ in range(n)]  # orders travelling to k's supplier
        self.incoming = np.full(n, float(f))                 # order received this week
        self.last_order = np.full(n, float(f))
        # logs
        T = self.T
        self.log = {k: np.zeros((T, n)) for k in
                    ["order", "incoming", "inv", "backlog", "cost", "shipped", "ip"]}
        self.log["filled_customer"] = np.zeros(T)
        self.log["filled_customer_gross"] = np.zeros(T)
        return self.observe()

    # inventory position of k: on hand - backlog + shipments in transit + orders in transit
    #                          + what the supplier owes k (supplier backlog)
    def inventory_position(self):
        ip = np.zeros(self.n)
        for k in range(self.n):
            ip[k] = self.inv[k] - self.backlog[k] + sum(self.ship_pipe[k]) + sum(self.order_pipe[k])
            if k < self.n - 1:
                ip[k] += self.backlog[k + 1]
        return ip

    def observe(self):
        return {"t": self.t, "inv": self.inv.copy(), "backlog": self.backlog.copy(),
                "incoming": self.incoming.copy(), "ip": self.inventory_position(),
                "last_order": self.last_order.copy()}

    # ---------------------------------------------------------------
    def step(self, orders):
        """orders: array of n non-negative order quantities decided this week."""
        t, n = self.t, self.n
        orders = np.maximum(0.0, np.asarray(orders, dtype=float))

        # 1) receive shipments
        for k in range(n):
            self.inv[k] += self.ship_pipe[k].pop(0)

        # 2) incoming orders this week: customer demand for retailer, else order from downstream
        self.incoming[0] = self.D[t]
        # (incoming for k>0 was set at the end of last week from the order pipeline)

        # 3) ship downstream (as much as possible of backlog + new order)
        shipped = np.zeros(n)
        prev_backlog0 = self.backlog[0]                     # retailer backlog carried into this week
        for k in range(n):
            need = self.backlog[k] + self.incoming[k]
            s = min(self.inv[k], need)
            shipped[k] = s
            self.inv[k] -= s
            self.backlog[k] = need - s
        # immediate fill: backlog is served first, so only shipments beyond it fill this week's demand
        self.log["filled_customer"][t] = min(self.D[t], max(0.0, shipped[0] - prev_backlog0))
        self.log["filled_customer_gross"][t] = min(self.D[t], shipped[0])   # pre-Dec-2026 definition (overstates fill)
        for k in range(1, n):
            self.ship_pipe[k - 1].append(shipped[k])
        # factory: production source is unlimited

        # 4) costs
        cost = self.h * self.inv + self.b * self.backlog

        # 5) place orders: order of k travels to supplier k+1 (order lead), factory -> production
        for k in range(n):
            self.order_pipe[k].append(orders[k])
        arrived = [self.order_pipe[k].pop(0) for k in range(n)]
        next_incoming = np.zeros(n)
        for k in range(n - 1):
            next_incoming[k + 1] = arrived[k]
        # factory's order enters production -> ship pipe of factory (delay = ship_lead)
        self.ship_pipe[n - 1].append(arrived[n - 1])
        self.last_order = orders.copy()

        # logs
        L = self.log
        L["order"][t], L["incoming"][t] = orders, self.incoming
        L["inv"][t], L["backlog"][t], L["cost"][t] = self.inv, self.backlog, cost
        L["shipped"][t], L["ip"][t] = shipped, self.inventory_position()

        self.incoming = next_incoming
        self.incoming[0] = self.D[t + 1] if t + 1 < self.T else self.D[t]
        self.t += 1
        return self.observe(), cost.sum(), self.t >= self.T
