//! Python's `statistics.median`, `statistics.fmean` (via `math.fsum`, CPython's exact summation) and
//! `analysis.percentiles`, so means and medians round exactly as in the Python tool.

/// CPython `math.fsum` (Lib/mathmodule.c: Shewchuk partials + the half-way rounding correction). Finite inputs.
pub fn fsum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut p: Vec<f64> = Vec::new();
    let mut special = 0.0f64;
    let mut inf_sum = 0.0f64;
    for x0 in xs {
        let mut x = x0;
        if !x.is_finite() {
            if x.is_infinite() {
                inf_sum += x;
            }
            special += x;
            continue;
        }
        let mut i = 0;
        for j in 0..p.len() {
            let mut y = p[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                p[i] = lo;
                i += 1;
            }
            x = hi;
        }
        p.truncate(i);
        p.push(x);
    }
    if special != 0.0 {
        return if inf_sum.is_nan() { f64::NAN } else { special };
    }
    let mut n = p.len();
    let mut hi = 0.0f64;
    let mut lo = 0.0f64;
    if n > 0 {
        n -= 1;
        hi = p[n];
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = p[n];
            hi = x + y;
            let yr = hi - x;
            lo = y - yr;
            if lo != 0.0 {
                break;
            }
        }
        if n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            let yr = x - hi;
            if y == yr {
                hi = x;
            }
        }
    }
    hi
}

/// `statistics.fmean` (fsum / n). Panics on empty input like Python raises.
pub fn fmean(xs: &[f64]) -> f64 {
    assert!(!xs.is_empty(), "fmean requires at least one data point");
    fsum(xs.iter().copied()) / xs.len() as f64
}

/// `statistics.median` of floats.
pub fn median(xs: &[f64]) -> f64 {
    assert!(!xs.is_empty(), "no median for empty data");
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// `analysis.percentiles`: median, p10 = s[n // 10], p90 = s[min(n - 1, 9n // 10)], min, max, n.
pub fn percentiles(xs: &[f64]) -> Option<[f64; 5]> {
    if xs.is_empty() {
        return None;
    }
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    Some([median(&s), s[n / 10], s[(n - 1).min(9 * n / 10)], s[0], s[n - 1]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsum_and_fmean_match_cpython() {
        assert_eq!(fsum([0.1; 10]), 1.0); // math.fsum([0.1] * 10)
        assert_eq!(fmean(&[0.1, 0.2, 0.3]), 0.19999999999999998); // statistics.fmean
        assert_eq!(fsum([1e100, 1.0, -1e100, 1e-100]), 1.0);
        assert_eq!(median(&[3.0, 1.0, 2.0, 4.0]), 2.5);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        let p = percentiles(&(1..=20).map(|x| x as f64).collect::<Vec<_>>()).unwrap();
        assert_eq!(p, [10.5, 3.0, 19.0, 1.0, 20.0]);
    }
}

/// Builtin `sum()` of floats (CPython >= 3.12: Neumaier compensated summation, starting from 0).
pub fn py_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut hi, mut lo) = (0.0f64, 0.0f64);
    for x in xs {
        let t = hi + x;
        if hi.abs() >= x.abs() {
            lo += (hi - t) + x;
        } else {
            lo += (x - t) + hi;
        }
        hi = t;
    }
    if lo != 0.0 && lo.is_finite() { hi + lo } else { hi }
}
