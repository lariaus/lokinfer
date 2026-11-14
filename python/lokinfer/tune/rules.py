"""Per-shape winners -> a tune rule string (the runtime's TuneRule; docs/autotuning.md "Rules")."""
from __future__ import annotations


def synthesize(var: str, points: list[tuple], tie: float = 0.02, default: str | None = None,
               noise_k: float = 3.0) -> str:
    """points: (shape value, measured winner, {choice: median seconds}) per shape. At each shape the choice is the
    `default` unless another choice beats it by more than max(`tie`, noise_k x the shape's measured noise, when the
    point carries it as a 4th element) (keep what works unless the data clearly says
    otherwise: 2026-11-11, picking nominal winners inside the noise produced a chaotic rule); without a default, the
    winner. Then runs of equal choices collapse into 'var<=last_value_of_the_run:choice' steps and a '*' fallback."""
    pts = sorted(points, key=lambda p: p[0])
    if not pts:
        raise ValueError("no points")
    chosen = []
    for p in pts:  # (value, winner, medians[, noise]): the margin grows with the noise measured at that shape
        _, w, med = p[:3]
        margin = max(tie, noise_k * p[3]) if len(p) > 3 else tie
        if default is not None and default in med and w in med and med[default] <= med[w] * (1 + margin):
            chosen.append(default)
        else:
            chosen.append(w)
    steps, i = [], 0
    while i < len(pts):
        j = i
        while j + 1 < len(pts) and chosen[j + 1] == chosen[i]:
            j += 1
        steps.append((pts[j][0], chosen[i]))
        i = j + 1
    if len(steps) == 1:
        return steps[0][1]
    return "; ".join(f"{var}<={b}:{c}" for b, c in steps[:-1]) + f"; *:{steps[-1][1]}"
