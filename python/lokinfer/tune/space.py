"""Search spaces: named runtime settings with candidate values (docs/autotuning.md)."""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field


@dataclass
class Param:
    """One runtime setting and its candidate values, in a meaningful order (neighbors = adjacent values)."""
    name: str
    values: list[str]

    def __post_init__(self):
        self.values = [str(v) for v in self.values]
        if not self.values:
            raise ValueError(f"param {self.name}: no values")


@dataclass
class Space:
    params: list[Param] = field(default_factory=list)

    @classmethod
    def parse(cls, specs: list[str]) -> "Space":
        """['k=v1,v2', 'k2=a,b'] -> Space."""
        ps = []
        for s in specs:
            k, _, vs = s.partition("=")
            if not k or not vs:
                raise ValueError(f"space entry '{s}': expected key=v1,v2,...")
            ps.append(Param(k.strip(), [v.strip() for v in vs.split(",") if v.strip()]))
        return cls(ps)

    @property
    def size(self) -> int:
        n = 1
        for p in self.params:
            n *= len(p.values)
        return n

    def grid(self) -> list[dict]:
        if not self.params:
            return [{}]
        return [dict(zip([p.name for p in self.params], combo))
                for combo in itertools.product(*[p.values for p in self.params])]

    def random(self, n: int, seed: int = 0) -> list[dict]:
        """n distinct configs drawn uniformly (all of them when the space is smaller)."""
        if n >= self.size:
            return self.grid()
        rng = random.Random(seed)
        seen, out = set(), []
        while len(out) < n:
            c = {p.name: rng.choice(p.values) for p in self.params}
            key = tuple(sorted(c.items()))
            if key not in seen:
                seen.add(key)
                out.append(c)
        return out

    def neighbors(self, config: dict, radius: int = 1) -> list[dict]:
        """Configs differing from `config` in one param by up to `radius` positions in its value list."""
        out = []
        for p in self.params:
            cur = config.get(p.name, p.values[0])
            i = p.values.index(cur) if cur in p.values else 0
            for d in range(-radius, radius + 1):
                j = i + d
                if d == 0 or not 0 <= j < len(p.values):
                    continue
                out.append({**config, p.name: p.values[j]})
        return out


def key_of(config: dict) -> str:
    """A stable, readable key for a config ("{}" for the defaults)."""
    return ",".join(f"{k}={config[k]}" for k in sorted(config)) or "{}"
