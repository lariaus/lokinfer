//! A tuner config: Python's `dict[str, str]` of runtime settings, with dict semantics (insertion order kept for
//! printing and JSON, assigning an existing key keeps its position, `{**a, **b}` merges, equality ignores order).
use serde_json::{Map, Value};

use crate::pyfmt::py_repr_str;

#[derive(Debug, Clone, Default)]
pub struct Config {
    items: Vec<(String, String)>,
}

impl Config {
    pub fn new() -> Self {
        Config { items: Vec::new() }
    }

    /// `dict(pairs)`: a later duplicate key overwrites the value, keeping the first position.
    pub fn from_pairs<K: Into<String>, V: Into<String>>(pairs: impl IntoIterator<Item = (K, V)>) -> Self {
        let mut c = Config::new();
        for (k, v) in pairs {
            c.insert(k, v);
        }
        c
    }

    /// `d[k] = v`.
    pub fn insert(&mut self, k: impl Into<String>, v: impl Into<String>) {
        let (k, v) = (k.into(), v.into());
        match self.items.iter_mut().find(|(x, _)| *x == k) {
            Some(slot) => slot.1 = v,
            None => self.items.push((k, v)),
        }
    }

    pub fn get(&self, k: &str) -> Option<&str> {
        self.items.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str())
    }

    pub fn contains_key(&self, k: &str) -> bool {
        self.items.iter().any(|(x, _)| x == k)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Items in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.items.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// `{**self, **other}`.
    pub fn merged(&self, other: &Config) -> Config {
        let mut c = self.clone();
        for (k, v) in other.iter() {
            c.insert(k, v);
        }
        c
    }

    /// `tuple(sorted(d.items()))`: an order-independent identity.
    pub fn sorted_items(&self) -> Vec<(String, String)> {
        let mut v = self.items.clone();
        v.sort();
        v
    }

    /// The JSON object (insertion order).
    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        for (k, v) in &self.items {
            m.insert(k.clone(), Value::String(v.clone()));
        }
        Value::Object(m)
    }

    /// From a JSON object of strings (other values are converted with Python's `str`).
    pub fn from_value(v: &Value) -> Option<Config> {
        let o = v.as_object()?;
        Some(Config::from_pairs(o.iter().map(|(k, x)| (k.clone(), crate::pyfmt::py_str(x)))))
    }

    /// Python's `repr(d)` / `str(d)`: `{'k': 'v', ...}`.
    pub fn py_repr(&self) -> String {
        let parts: Vec<String> =
            self.items.iter().map(|(k, v)| format!("{}: {}", py_repr_str(k), py_repr_str(v))).collect();
        format!("{{{}}}", parts.join(", "))
    }
}

impl PartialEq for Config {
    /// dict equality: same keys and values, any order.
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl Eq for Config {}
