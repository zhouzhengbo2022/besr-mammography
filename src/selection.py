"""Paper Eqs. 2-9. No historical coverage guard or additional quotas."""
import numpy as np
from breastreason.bilateral_selection.selectors import spatial


class JointObjective:
    def __init__(self, scores, grid, edges, confidence, config):
        self.config = config
        self.grid = np.asarray(grid)
        z = np.asarray(scores, dtype=float)
        self.nt = len(z); self.n = len(self.grid); self.nr = self.n-self.nt
        conf = np.asarray(confidence, dtype=float)
        if not self.nt or self.nr <= 0 or conf.shape != z.shape or not np.isfinite(z).all():
            raise ValueError("Need finite target scores and two image grids")
        if not np.isfinite(conf).all() or np.any((conf < 0) | (conf > 1)):
            raise ValueError("Invalid match concentration")
        if not np.all(self.grid[:self.nt, 0] == 0) or not np.all(self.grid[self.nt:, 0] == 1):
            raise ValueError("Original target-then-reference token order required")
        self.p = np.exp(z-z.max()); self.p /= self.p.sum()
        self.neighbors = [np.flatnonzero(np.abs(self.grid[:self.nt, 1:3]-self.grid[i, 1:3]).max(1)
                                       <= config.coverage_radius) for i in range(self.nt)]
        self.detail = np.array([config.detail_weight*(self.p[i]+np.abs(self.p[ns]-self.p[i]).mean())
                                for i, ns in enumerate(self.neighbors)])
        unique = {}
        for t, r, probability in edges:
            if int(t) != t or int(r) != r or not 0 <= t < self.nt or not self.nt <= r < self.n:
                raise ValueError("Edge must use original target/reference indices")
            if not np.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Invalid correspondence probability")
            unique[int(t), int(r)-self.nt] = max(unique.get((int(t), int(r)-self.nt), 0), probability)
        keys = sorted(unique)
        self.ti = np.array([t for t, _ in keys], dtype=int)
        self.ri = np.array([r for _, r in keys], dtype=int)
        raw = np.array([unique[key] for key in keys], dtype=float)
        maximum = np.zeros(self.nt); np.maximum.at(maximum, self.ti, raw)
        self.rel = np.divide(raw, maximum[self.ti], out=np.zeros_like(raw), where=maximum[self.ti] > 0)
        self.a = config.pair_weight*self.p*conf

    def state(self, selected):
        represented = np.zeros(self.nt); best = np.zeros(self.nt)
        for i in np.flatnonzero(selected[:self.nt]):
            represented[self.neighbors[i]] = np.maximum(represented[self.neighbors[i]], self.config.neighbor_credit)
            represented[i] = 1
        np.maximum.at(best, self.ti, self.rel*selected[self.nt+self.ri])
        return represented, best

    def value(self, selected):
        represented, best = self.state(selected)
        return float(self.p@represented+self.detail@selected[:self.nt]+
                     (self.a*best)@selected[:self.nt])

    def candidates(self, selected, remaining):
        represented, best = self.state(selected)
        credit = self.config.neighbor_credit
        gain = np.array([np.sum(self.p[ns]*np.maximum(credit-represented[ns], 0))
                         + self.p[i]*(1-max(credit, represented[i]))
                         for i, ns in enumerate(self.neighbors)])
        target = gain+self.detail+self.a*best
        reference = np.bincount(self.ri, weights=self.a[self.ti]*selected[self.ti]*
                               np.maximum(self.rel-best[self.ti], 0), minlength=self.nr)
        options = [(float(target[t]), 2, -int(t), (int(t),)) for t in np.flatnonzero(~selected[:self.nt])]
        options += [(float(reference[r]), 1, -int(self.nt+r), (int(self.nt+r),))
                    for r in np.flatnonzero(~selected[self.nt:])]
        if remaining >= 2:
            for t, r, q in zip(self.ti, self.ri, self.rel):
                if not selected[t] and not selected[self.nt+r] and q > 0 and self.a[t] > 0:
                    score = (target[t]+reference[r]+self.a[t]*max(q-best[t], 0))/2
                    options.append((float(score), 0, -int(t), (int(t), int(self.nt+r))))
        return options


def select(scores, grid, edges, confidence, config):
    """Image-derived inputs only; hard indices have no gradient."""
    config.validate()
    obj = JointObjective(scores, grid, edges, confidence, config)
    k = min(config.k, obj.n)
    selected = np.zeros(obj.n, dtype=bool)
    anchors = spatial(np.arange(obj.nt), obj.grid, min(obj.nt, k//config.anchor_divisor))
    selected[anchors] = True
    trace = []
    while selected.sum() < k:
        choice = max(obj.candidates(selected, k-int(selected.sum())), key=lambda x: x[:3])
        before = obj.value(selected)
        selected[list(choice[3])] = True
        trace.append(dict(indices=list(choice[3]), gain=obj.value(selected)-before, gain_per_token=choice[0]))
    ids = np.flatnonzero(selected).tolist()
    represented, best = obj.state(selected)
    return ids, dict(selected_original_indices=ids, retained_tokens=len(ids),
                     per_image=[int(selected[:obj.nt].sum()), int(selected[obj.nt:].sum())],
                     anchors=list(map(int, anchors)), objective=obj.value(selected),
                     predicted_coverage=float(obj.p@represented),
                     pair_utility=float((obj.a*best)@selected[:obj.nt]),
                     coverage_safeguard=False, ground_truth_used=False, additions=trace)
