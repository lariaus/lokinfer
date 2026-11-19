//! lokinfer/tune/space.py: search spaces, named runtime settings with candidate values (docs/autotuning.md).
use std::collections::HashSet;

use super::config::Config;
use crate::pyrandom::PyRandom;

/// One runtime setting and its candidate values, in a meaningful order (neighbors = adjacent values).
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub values: Vec<String>,
}

impl Param {
    /// Errors as Python's ValueError: `param <name>: no values`.
    pub fn new(name: impl Into<String>, values: Vec<String>) -> Result<Param, String> {
        let name = name.into();
        if values.is_empty() {
            return Err(format!("param {name}: no values"));
        }
        Ok(Param { name, values })
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Space {
    pub params: Vec<Param>,
}

impl Space {
    /// `['k=v1,v2', 'k2=a,b']` -> Space. Errors carry Python's ValueError text.
    pub fn parse<S: AsRef<str>>(specs: &[S]) -> Result<Space, String> {
        let mut ps = Vec::new();
        for s in specs {
            let s = s.as_ref();
            let (k, vs) = match s.split_once('=') {
                Some((k, vs)) => (k, vs),
                None => (s, ""),
            };
            if k.is_empty() || vs.is_empty() {
                return Err(format!("space entry '{s}': expected key=v1,v2,..."));
            }
            let values = vs.split(',').map(str::trim).filter(|v| !v.is_empty()).map(String::from).collect();
            ps.push(Param::new(k.trim(), values)?);
        }
        Ok(Space { params: ps })
    }

    /// The number of configs (saturating; Python's int is unbounded).
    pub fn size(&self) -> u128 {
        self.params.iter().fold(1u128, |n, p| n.saturating_mul(p.values.len() as u128))
    }

    /// The full product, in `itertools.product` order (the last param varies fastest).
    pub fn grid(&self) -> Vec<Config> {
        let mut out = vec![Config::new()];
        for p in &self.params {
            let mut next = Vec::with_capacity(out.len() * p.values.len());
            for c in &out {
                for v in &p.values {
                    let mut c2 = c.clone();
                    c2.insert(p.name.clone(), v.clone());
                    next.push(c2);
                }
            }
            out = next;
        }
        out
    }

    /// n distinct configs drawn uniformly (all of them when the space is smaller): `random.Random(seed)`, one
    /// `rng.choice(values)` per param in order, redrawn while already seen.
    pub fn random(&self, n: usize, seed: u64) -> Vec<Config> {
        if n as u128 >= self.size() {
            return self.grid();
        }
        let mut rng = PyRandom::new(seed);
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        while out.len() < n {
            let c = Config::from_pairs(
                self.params.iter().map(|p| (p.name.clone(), p.values[rng.choice_index(p.values.len())].clone())),
            );
            if seen.insert(c.sorted_items()) {
                out.push(c);
            }
        }
        out
    }

    /// Configs differing from `config` in one param by up to `radius` positions in its value list.
    pub fn neighbors(&self, config: &Config, radius: usize) -> Vec<Config> {
        let mut out = Vec::new();
        let r = radius as i64;
        for p in &self.params {
            let cur = config.get(&p.name).unwrap_or(&p.values[0]);
            let i = p.values.iter().position(|v| v == cur).unwrap_or(0) as i64;
            for d in -r..=r {
                let j = i + d;
                if d == 0 || j < 0 || j >= p.values.len() as i64 {
                    continue;
                }
                let mut c = config.clone();
                c.insert(p.name.clone(), p.values[j as usize].clone());
                out.push(c);
            }
        }
        out
    }
}

/// A stable, readable key for a config ("{}" for the defaults): `k=v` sorted by key, comma-joined.
pub fn key_of(config: &Config) -> String {
    let mut keys: Vec<&str> = config.iter().map(|(k, _)| k).collect();
    keys.sort();
    let s = keys.iter().map(|k| format!("{k}={}", config.get(k).unwrap_or(""))).collect::<Vec<_>>().join(",");
    if s.is_empty() {
        "{}".into()
    } else {
        s
    }
}
