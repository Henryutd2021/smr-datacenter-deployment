"""Module capital costs for the executed year of an annual planning window.

Order-based factory learning uses unique national prefix slots. Assignment to
sites is optimized, but an expensive earlier slot cannot be skipped. Forecast
orders retain entry-year prices until their own annual execution solve. Site
COD learning never credits parallel, unfinished modules with completed work.
"""
import math
from dataclasses import replace


class ModuleCosts:
    def __init__(self, window):
        self.w = w = window
        m, p = w.m, w.p
        self.factory = {k: w.factory[k[1]] * w.N[k] for k in w.batches}
        self.onsite = {k: w.onsite[k[0]][k[1]] * w.N[k] for k in w.batches}
        self.factory_slots = {}
        self.factory_prices = {}
        self.site_slots = {}
        self.site_prices = {}
        current = [k for k in w.batches if k[2] == w.year]
        factory_learns = current and any(c.bucket == "factory" and c.k != 1.0
                                         for c in w.co.learning.sets[current[0][1]].components)
        if factory_learns and w.co.learning.clock == "order":
            design = current[0][1]
            remaining = sum(w.batches[k].max_packs for k in current)
            committed = sum(c.packs for c in w.co.records.commitments if c.order_year == w.year)
            count = min(remaining, max(p.caps[design][w.year] - committed, 0))
            if p.national_cap_mwe:
                count = min(count, max(math.floor(p.national_cap_mwe[w.year] / p.designs[design].cap_mwe + 1e-9) - committed, 0))
            experience = w.co.learning.units(design)
            for k in current:
                self.factory_slots[k] = list(range(1, count + 1))
            self.factory_prices = {j: float(w.co.learning.sets[design].factory_cost(experience + j)) * w.co.cost_deflator
                                   for j in range(1, count + 1)}
            self.factory_slot = m.var("FactorySlot", [(*k, j) for k in current for j in self.factory_slots[k]], vtype="B")
            for k in current:
                w.add(sum(self.factory_slot[(*k, j)] for j in self.factory_slots[k]) == w.N[k])
                self.factory[k] = sum(self.factory_prices[j] * self.factory_slot[(*k, j)] for j in self.factory_slots[k])
            for j in range(1, count + 1):
                used = sum(self.factory_slot[(*k, j)] for k in current)
                w.add(used <= 1)
                if j > 1:
                    w.add(used <= sum(self.factory_slot[(*k, j - 1)] for k in current))
            self.factory_experience = experience

        onsite_learns = current and any(c.bucket == "onsite" and c.k != 1.0
                                        for c in w.co.learning.sets[current[0][1]].components)
        if onsite_learns and p.cfg.get("onsite_learning_milestone", "cod") == "order":
            # Optional order-clock assumption: local indices are also prefixes.
            for k in current:
                self.site_slots[k] = list(range(1, w.batches[k].max_packs + 1))
                base = sum(c.packs for c in w.co.committed.get(k[0], []))
                self.site_prices[k] = {j: w.co.learning.onsite_cost(k[1], base + j) * w.co.cost_deflator
                                       for j in self.site_slots[k]}
            self.site_slot = m.var("SiteSlot", [(*k, j) for k in current for j in self.site_slots[k]], vtype="B")
            for k in current:
                w.add(sum(self.site_slot[(*k, j)] for j in self.site_slots[k]) == w.N[k])
                for j in self.site_slots[k][1:]:
                    w.add(self.site_slot[(*k, j)] <= self.site_slot[(*k, j - 1)])
                self.onsite[k] = sum(self.site_prices[k][j] * self.site_slot[(*k, j)] for j in self.site_slots[k])

        self.capex = {k: self.factory[k] + self.onsite[k] - p.policy.capex_pass_through_usd_per_kw() * w.N[k]
                      for k in w.batches}

    def scaled(self, key, spec, function):
        """Sum an affine per-module financial function using actual total CAPEX."""
        zero = function(replace(spec, capex_usd_per_kw=0.0))
        one = function(replace(spec, capex_usd_per_kw=1.0))
        return zero * self.w.N[key] + (one - zero) * self.capex[key]

    def executed(self, key, count):
        """(national order index, factory $/kWe, onsite $/kWe) for each module."""
        w = self.w
        if key in self.factory_slots:
            indices = [j for j in self.factory_slots[key] if w.value(self.factory_slot[(*key, j)]) > .5]
            factory = [(self.factory_experience + j, self.factory_prices[j]) for j in indices]
        else:
            start = w.co.learning.ordered[key[1]]
            factory = [(start + j, w.factory[key[1]]) for j in range(1, count + 1)]
        if len(factory) != count:
            raise RuntimeError("Executed module count does not match national factory slots")
        onsite = ([self.site_prices[key][j] for j in range(1, count + 1)] if key in self.site_slots
                  else [w.onsite[key[0]][key[1]]] * count)
        return [(index, cost, os) for (index, cost), os in zip(factory, onsite)]
