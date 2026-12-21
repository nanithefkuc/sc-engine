use core::cmp::Ordering;
#[cfg(feature = "parallel")]
use sc_engine::sc::decode_batch_par_into as sc_decode_batch_par_into;
use sc_engine::sc::{ScDecoder, decode_batch_into as sc_decode_batch_into};
#[cfg(feature = "parallel")]
use sc_engine::scl::decode_batch_par_into as scl_decode_batch_par_into;
use sc_engine::scl::{SclDecoder, decode_batch_into as scl_decode_batch_into};
use sc_engine::tree::{FrozenSpec, PolarTree, polar_transform_in_place};
use sc_engine::{DecodeReport, Error, PathMetric, Rule, Traversal};

const I32_POS_INF: i32 = i32::MAX;
const I32_NEG_INF: i32 = -i32::MAX;
const I32_FINITE_MAX: i32 = i32::MAX - 1;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_i8(&mut self, max_mag: i8) -> i8 {
        let span = i64::from(max_mag) * 2 + 1;
        let r = (self.next_u64() % span.cast_unsigned()).cast_signed();
        i8::try_from(r - i64::from(max_mag)).expect("in range")
    }

    fn next_i16(&mut self, max_mag: i16) -> i16 {
        let span = i64::from(max_mag) * 2 + 1;
        let r = (self.next_u64() % span.cast_unsigned()).cast_signed();
        i16::try_from(r - i64::from(max_mag)).expect("in range")
    }
}

#[derive(Clone)]
enum OracleConstraint {
    Free,
    Static(u8),
    Dynamic { constant: u8, deps: Vec<usize> },
}

fn compile_oracle_spec(spec: &[FrozenSpec<'_>]) -> Vec<OracleConstraint> {
    spec.iter()
        .map(|&s| match s {
            FrozenSpec::Free => OracleConstraint::Free,
            FrozenSpec::FrozenZero => OracleConstraint::Static(0),
            FrozenSpec::FrozenOne => OracleConstraint::Static(1),
            FrozenSpec::Affine {
                constant,
                dependencies,
            } => {
                if dependencies.is_empty() {
                    OracleConstraint::Static(u8::from(constant))
                } else {
                    OracleConstraint::Dynamic {
                        constant: u8::from(constant),
                        deps: dependencies.to_vec(),
                    }
                }
            }
        })
        .collect()
}

fn naive_polar_transform(u: &[u8]) -> Vec<u8> {
    let n = u.len();
    let mut x = vec![0u8; n];
    for (j, dst) in x.iter_mut().enumerate() {
        let mut acc = 0u8;
        for (i, &ui) in u.iter().enumerate() {
            if (i & j) == j {
                acc ^= ui;
            }
        }
        *dst = acc;
    }
    x
}

fn check_constraints(spec: &[OracleConstraint], u: &[u8]) -> bool {
    for (i, c) in spec.iter().enumerate() {
        match c {
            OracleConstraint::Free => {}
            OracleConstraint::Static(v) => {
                if u[i] != *v {
                    return false;
                }
            }
            OracleConstraint::Dynamic { constant, deps } => {
                let mut acc = *constant;
                for &d in deps {
                    acc ^= u[d];
                }
                if u[i] != acc {
                    return false;
                }
            }
        }
    }
    true
}

#[derive(Clone)]
struct OraclePath<E, P> {
    u: Vec<u8>,
    pm: P,
    lex: usize,
    alpha_stack: Vec<Vec<E>>,
    beta: Vec<u8>,
}

#[derive(Clone, Debug)]
struct OracleCand {
    u_hat: Vec<u8>,
    x_hat: Vec<u8>,
    pm: PathMetric,
}

trait OracleNum: Sized {
    type Elem: Copy;
    type Pm: Copy;
    const ZERO_PM: Self::Pm;
    fn cmp_pm(a: Self::Pm, b: Self::Pm) -> Ordering;
    fn add_pm(a: Self::Pm, b: Self::Pm) -> Self::Pm;
    fn to_metric(pm: Self::Pm) -> PathMetric;
    fn f_op(a: Self::Elem, b: Self::Elem) -> Self::Elem;
    fn g_op(a: Self::Elem, b: Self::Elem, bit: u8) -> Result<Self::Elem, ()>;
    fn leaf_delta(v: Self::Elem, bit: u8) -> Option<Self::Pm>;
}

struct OracleI32;

impl OracleNum for OracleI32 {
    type Elem = i32;
    type Pm = u64;
    const ZERO_PM: u64 = 0;

    fn cmp_pm(a: u64, b: u64) -> Ordering {
        a.cmp(&b)
    }

    fn add_pm(a: u64, b: u64) -> u64 {
        a + b
    }

    fn to_metric(pm: u64) -> PathMetric {
        PathMetric::Integer(pm)
    }

    fn f_op(a: i32, b: i32) -> i32 {
        let m = a.unsigned_abs().min(b.unsigned_abs());
        if m == 0 {
            0
        } else if (a < 0) ^ (b < 0) {
            -i32::try_from(m).expect("fits i32")
        } else {
            i32::try_from(m).expect("fits i32")
        }
    }

    fn g_op(a: i32, b: i32, bit: u8) -> Result<i32, ()> {
        let a_s = if (bit & 1) == 0 { a } else { -a };
        let a_inf = a_s == I32_POS_INF || a_s == I32_NEG_INF;
        let b_inf = b == I32_POS_INF || b == I32_NEG_INF;
        match (a_inf, b_inf) {
            (false, false) => Ok((b + a_s).clamp(-I32_FINITE_MAX, I32_FINITE_MAX)),
            (true, false) => Ok(a_s),
            (false, true) => Ok(b),
            (true, true) => {
                if a_s == b {
                    Ok(a_s)
                } else {
                    Err(())
                }
            }
        }
    }

    fn leaf_delta(v: i32, bit: u8) -> Option<u64> {
        let hard = u8::from(v < 0);
        if v == I32_POS_INF || v == I32_NEG_INF {
            (bit == hard).then_some(0)
        } else if bit == hard {
            Some(0)
        } else {
            Some(u64::from(v.unsigned_abs()))
        }
    }
}

struct OracleF32<const EXACT: bool>;

fn canonicalize_f32_channel(v: f32) -> f32 {
    if v.is_nan() || v == 0.0 {
        0.0
    } else if v.is_infinite() {
        v
    } else {
        v.clamp(-1.0e6, 1.0e6)
    }
}

impl<const EXACT: bool> OracleNum for OracleF32<EXACT> {
    type Elem = f32;
    type Pm = f64;
    const ZERO_PM: f64 = 0.0;

    fn cmp_pm(a: f64, b: f64) -> Ordering {
        a.total_cmp(&b)
    }

    fn add_pm(a: f64, b: f64) -> f64 {
        a + b
    }

    fn to_metric(pm: f64) -> PathMetric {
        PathMetric::Real(pm)
    }

    fn f_op(a: f32, b: f32) -> f32 {
        if !EXACT {
            let m = a.abs().min(b.abs());
            if m == 0.0 {
                0.0
            } else if a.is_sign_negative() ^ b.is_sign_negative() {
                -m
            } else {
                m
            }
        } else {
            if a == 0.0 || b == 0.0 {
                return 0.0;
            }
            let neg = a.is_sign_negative() ^ b.is_sign_negative();
            let aa = f64::from(a.abs());
            let ab = f64::from(b.abs());
            let mag = if aa.is_infinite() && ab.is_infinite() {
                f64::INFINITY
            } else if aa.is_infinite() {
                ab
            } else if ab.is_infinite() {
                aa
            } else {
                let sum = aa + ab;
                let diff = (aa - ab).abs();
                let sp_sum = (-sum).exp().ln_1p();
                let sp_diff = (-diff).exp().ln_1p();
                (aa.min(ab) + sp_sum - sp_diff).max(0.0)
            };
            if mag == 0.0 {
                0.0
            } else if mag.is_infinite() {
                if neg {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                }
            } else {
                #[allow(clippy::cast_possible_truncation)]
                let signed = (if neg { -mag } else { mag }) as f32;
                let clamped = signed.clamp(-1.0e6, 1.0e6);
                if clamped == 0.0 { 0.0 } else { clamped }
            }
        }
    }

    fn g_op(a: f32, b: f32, bit: u8) -> Result<f32, ()> {
        let a_s = if (bit & 1) == 0 { a } else { -a };
        let res = match (a_s.is_infinite(), b.is_infinite()) {
            (false, false) => {
                let s = (b + a_s) + 0.0;
                if EXACT {
                    s.clamp(-1.0e6, 1.0e6)
                } else if s.is_infinite() {
                    s.signum() * f32::MAX
                } else {
                    s
                }
            }
            (true, false) => a_s,
            (false, true) => b,
            (true, true) => {
                if a_s.is_sign_negative() != b.is_sign_negative() {
                    return Err(());
                }
                a_s
            }
        };
        Ok(if res == 0.0 { 0.0 } else { res })
    }

    fn leaf_delta(v: f32, bit: u8) -> Option<f64> {
        let hard = u8::from(v < 0.0);
        if v.is_infinite() {
            (bit == hard).then_some(0.0)
        } else {
            let abs_v = f64::from(v.abs());
            let base = if bit == hard { 0.0 } else { abs_v };
            if EXACT {
                Some(base + (-abs_v).exp().ln_1p())
            } else {
                Some(base)
            }
        }
    }
}

type OraclePaths<N> = Vec<OraclePath<<N as OracleNum>::Elem, <N as OracleNum>::Pm>>;

fn oracle_rec<N: OracleNum>(
    spec: &[OracleConstraint],
    list_size: usize,
    offset: usize,
    size: usize,
    mut paths: OraclePaths<N>,
) -> Result<OraclePaths<N>, Error> {
    if size == 1 {
        let mut forks: Vec<(usize, N::Pm, usize, u8)> = Vec::new();
        for (idx, path) in paths.iter().enumerate() {
            let alpha = path.alpha_stack.last().expect("alpha present")[0];
            match &spec[offset] {
                OracleConstraint::Free => {
                    for b in 0..=1u8 {
                        if let Some(d) = N::leaf_delta(alpha, b) {
                            forks.push((idx, N::add_pm(path.pm, d), path.lex, b));
                        }
                    }
                }
                OracleConstraint::Static(v) => {
                    if let Some(d) = N::leaf_delta(alpha, *v) {
                        forks.push((idx, N::add_pm(path.pm, d), path.lex, *v));
                    }
                }
                OracleConstraint::Dynamic { constant, deps } => {
                    let mut val = *constant;
                    for &d in deps {
                        val ^= path.u[d];
                    }
                    if let Some(d) = N::leaf_delta(alpha, val) {
                        forks.push((idx, N::add_pm(path.pm, d), path.lex, val));
                    }
                }
            }
        }
        if forks.is_empty() {
            return Err(Error::EmptySupport { bit: offset });
        }
        forks.sort_by(|a, b| {
            N::cmp_pm(a.1, b.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        forks.truncate(list_size);

        let mut lex_indices: Vec<usize> = (0..forks.len()).collect();
        lex_indices.sort_by(|&a, &b| {
            forks[a]
                .2
                .cmp(&forks[b].2)
                .then_with(|| forks[a].3.cmp(&forks[b].3))
        });
        let mut dense_lex = vec![0usize; forks.len()];
        for (rank, &idx) in lex_indices.iter().enumerate() {
            dense_lex[idx] = rank;
        }

        let mut out = Vec::with_capacity(forks.len());
        for (i, &(p_idx, pm, _, bit)) in forks.iter().enumerate() {
            let mut next = paths[p_idx].clone();
            next.alpha_stack.pop();
            next.u[offset] = bit;
            next.pm = pm;
            next.lex = dense_lex[i];
            next.beta = vec![bit];
            out.push(next);
        }
        return Ok(out);
    }

    let half = size / 2;
    for path in &mut paths {
        let parent_alpha = path.alpha_stack.last().expect("parent alpha");
        let mut left_alpha = Vec::with_capacity(half);
        for j in 0..half {
            left_alpha.push(N::f_op(parent_alpha[j], parent_alpha[half + j]));
        }
        path.alpha_stack.push(left_alpha);
    }

    let left_out = oracle_rec::<N>(spec, list_size, offset, half, paths)?;

    let mut right_paths = Vec::with_capacity(left_out.len());
    for mut path in left_out {
        let parent_alpha = path.alpha_stack.last().expect("parent alpha");
        let mut right_alpha = Vec::with_capacity(half);
        let mut ok = true;
        for j in 0..half {
            match N::g_op(parent_alpha[j], parent_alpha[half + j], path.beta[j]) {
                Ok(v) => right_alpha.push(v),
                Err(()) => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            path.alpha_stack.push(right_alpha);
            right_paths.push(path);
        }
    }

    if right_paths.is_empty() {
        return Err(Error::EmptySupport { bit: offset + half });
    }

    right_paths.sort_by_key(|a| a.lex);
    for (rank, path) in right_paths.iter_mut().enumerate() {
        path.lex = rank;
    }

    let right_out = oracle_rec::<N>(spec, list_size, offset + half, half, right_paths)?;

    let mut combined = Vec::with_capacity(right_out.len());
    for mut path in right_out {
        path.alpha_stack.pop();
        let beta_left = naive_polar_transform(&path.u[offset..offset + half]);
        let beta_right = &path.beta;
        let mut full_beta = Vec::with_capacity(size);
        for j in 0..half {
            full_beta.push(beta_left[j] ^ beta_right[j]);
        }
        full_beta.extend_from_slice(beta_right);
        path.beta = full_beta;
        combined.push(path);
    }
    Ok(combined)
}

fn run_oracle<N: OracleNum>(
    spec: &[FrozenSpec<'_>],
    list_size: usize,
    root_alpha: Vec<N::Elem>,
) -> Result<Vec<OracleCand>, Error> {
    let n = spec.len();
    let compiled = compile_oracle_spec(spec);
    let init = vec![OraclePath {
        u: vec![0u8; n],
        pm: N::ZERO_PM,
        lex: 0,
        alpha_stack: vec![root_alpha],
        beta: Vec::new(),
    }];
    let mut survivors = oracle_rec::<N>(&compiled, list_size, 0, n, init)?;
    survivors.sort_by(|a, b| N::cmp_pm(a.pm, b.pm).then_with(|| a.lex.cmp(&b.lex)));
    Ok(survivors
        .into_iter()
        .map(|p| {
            let x_hat = naive_polar_transform(&p.u);
            assert_eq!(x_hat, p.beta);
            OracleCand {
                u_hat: p.u,
                x_hat,
                pm: N::to_metric(p.pm),
            }
        })
        .collect())
}

fn ingest_i8(ch: &[i8]) -> Vec<i32> {
    ch.iter()
        .map(|&v| {
            if v == 127 {
                I32_POS_INF
            } else if v == -127 {
                I32_NEG_INF
            } else {
                i32::from(v.clamp(-63, 63))
            }
        })
        .collect()
}

fn ingest_i16(ch: &[i16]) -> Vec<i32> {
    ch.iter()
        .map(|&v| {
            if v == 32_767 {
                I32_POS_INF
            } else if v == -32_767 {
                I32_NEG_INF
            } else {
                i32::from(v.clamp(-16_383, 16_383))
            }
        })
        .collect()
}

fn ingest_f32(ch: &[f32]) -> Vec<f32> {
    ch.iter().map(|&v| canonicalize_f32_channel(v)).collect()
}

fn metrics_match(rule: Rule, is_float: bool, got: PathMetric, expected: PathMetric) -> bool {
    match (got, expected) {
        (PathMetric::Integer(a), PathMetric::Integer(b)) => a == b,
        (PathMetric::Real(a), PathMetric::Real(b)) => {
            if rule == Rule::Exact {
                (a - b).abs() < 1.0e-10
            } else if is_float {
                (a - b).abs() <= 1.0e-5 * (1.0 + a.abs().max(b.abs()))
            } else {
                a.to_bits() == b.to_bits()
            }
        }
        _ => false,
    }
}

fn verify_sc_and_scl_i8(
    spec: &[FrozenSpec<'_>],
    tree: &PolarTree,
    ch: &[i8],
    list_sizes: &[usize],
) {
    let oracle_in = ingest_i8(ch);
    let compiled_spec = compile_oracle_spec(spec);

    // SC: Canonical & Fast vs naive L=1 oracle
    let oracle_sc = run_oracle::<OracleI32>(spec, 1, oracle_in.clone());
    let dec_c = ScDecoder::new(tree, Rule::MinSum, Traversal::Canonical).unwrap();
    let dec_f = ScDecoder::new(tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_c = dec_c.workspace::<i8>().unwrap();
    let mut ws_f = dec_f.workspace::<i8>().unwrap();
    let mut out_c = vec![0xA5u8; ch.len()];
    let mut out_f = vec![0xA5u8; ch.len()];
    let rc = dec_c.decode_into(ch, &mut ws_c, &mut out_c);
    let rf = dec_f.decode_into(ch, &mut ws_f, &mut out_f);
    assert_eq!(rc, rf);
    assert_eq!(out_c, out_f);
    assert_eq!(ws_c.u_hat(), ws_f.u_hat());
    assert_eq!(ws_c.x_hat(), ws_f.x_hat());

    match (rc, oracle_sc) {
        (Ok(rep), Ok(cands)) => {
            assert_eq!(rep.surviving_paths, 1);
            assert_eq!(rep.selected_rank, 0);
            assert_eq!(rep.path_metric, cands[0].pm);
            assert_eq!(out_c, cands[0].u_hat);
            assert_eq!(ws_c.x_hat(), Some(cands[0].x_hat.as_slice()));
            assert!(check_constraints(&compiled_spec, &out_c));
        }
        (Err(e1), Err(e2)) => {
            assert_eq!(e1, e2);
            assert_eq!(out_c, vec![0xA5u8; ch.len()]);
            assert_eq!(ws_c.u_hat(), None);
            assert_eq!(ws_c.x_hat(), None);
        }
        (a, b) => panic!("SC i8 mismatch: got={a:?} oracle={b:?}"),
    }

    // SCL: Canonical & Fast vs naive oracle
    for &l in list_sizes {
        let oracle = run_oracle::<OracleI32>(spec, l, oracle_in.clone());
        let sdec_c = SclDecoder::new(tree, l, Rule::MinSum, Traversal::Canonical).unwrap();
        let sdec_f = SclDecoder::new(tree, l, Rule::MinSum, Traversal::Fast).unwrap();
        let mut sws_c = sdec_c.workspace::<i8>().unwrap();
        let mut sws_f = sdec_f.workspace::<i8>().unwrap();
        let mut sout_c = vec![0x5Au8; ch.len()];
        let mut sout_f = vec![0x5Au8; ch.len()];
        let srep_c = sdec_c.decode_into(ch, &mut sws_c, &mut sout_c);
        let srep_f = sdec_f.decode_into(ch, &mut sws_f, &mut sout_f);
        assert_eq!(srep_c, srep_f);
        assert_eq!(sout_c, sout_f);

        let got_c: Vec<_> = sws_c.candidates().collect();
        let got_f: Vec<_> = sws_f.candidates().collect();
        assert_eq!(got_c.len(), got_f.len());
        for (a, b) in got_c.iter().zip(&got_f) {
            assert_eq!(a.u_hat, b.u_hat);
            assert_eq!(a.x_hat, b.x_hat);
            assert_eq!(a.path_metric, b.path_metric);
        }

        match (srep_c, oracle) {
            (Ok(rep), Ok(exp)) => {
                assert_eq!(rep.surviving_paths, exp.len());
                assert_eq!(got_c.len(), exp.len());
                assert_eq!(sout_c, exp[0].u_hat);
                for (g, e) in got_c.iter().zip(&exp) {
                    assert_eq!(g.u_hat, e.u_hat.as_slice());
                    assert_eq!(g.x_hat, e.x_hat.as_slice());
                    assert_eq!(g.path_metric, e.pm);
                    assert!(check_constraints(&compiled_spec, g.u_hat));
                }
            }
            (Err(e1), Err(e2)) => {
                assert_eq!(e1, e2);
                assert_eq!(sout_c, vec![0x5Au8; ch.len()]);
                assert_eq!(sws_c.candidates().len(), 0);
            }
            (a, b) => panic!("SCL i8 L={l} mismatch: got={a:?} oracle={b:?}"),
        }
    }
}

fn verify_sc_and_scl_i16(
    spec: &[FrozenSpec<'_>],
    tree: &PolarTree,
    ch: &[i16],
    list_sizes: &[usize],
) {
    let oracle_in = ingest_i16(ch);
    let oracle_sc = run_oracle::<OracleI32>(spec, 1, oracle_in.clone());
    let dec_c = ScDecoder::new(tree, Rule::MinSum, Traversal::Canonical).unwrap();
    let dec_f = ScDecoder::new(tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut ws_c = dec_c.workspace::<i16>().unwrap();
    let mut ws_f = dec_f.workspace::<i16>().unwrap();
    let mut out_c = vec![0u8; ch.len()];
    let mut out_f = vec![0u8; ch.len()];
    let rc = dec_c.decode_into(ch, &mut ws_c, &mut out_c);
    let rf = dec_f.decode_into(ch, &mut ws_f, &mut out_f);
    assert_eq!(rc, rf);
    assert_eq!(out_c, out_f);
    if let (Ok(rep), Ok(cands)) = (rc, oracle_sc) {
        assert_eq!(rep.path_metric, cands[0].pm);
        assert_eq!(out_c, cands[0].u_hat);
    }

    for &l in list_sizes {
        let oracle = run_oracle::<OracleI32>(spec, l, oracle_in.clone());
        let sdec_c = SclDecoder::new(tree, l, Rule::MinSum, Traversal::Canonical).unwrap();
        let sdec_f = SclDecoder::new(tree, l, Rule::MinSum, Traversal::Fast).unwrap();
        let mut sws_c = sdec_c.workspace::<i16>().unwrap();
        let mut sws_f = sdec_f.workspace::<i16>().unwrap();
        let mut sout_c = vec![0u8; ch.len()];
        let mut sout_f = vec![0u8; ch.len()];
        let rc = sdec_c.decode_into(ch, &mut sws_c, &mut sout_c);
        let rf = sdec_f.decode_into(ch, &mut sws_f, &mut sout_f);
        assert_eq!(rc, rf);
        assert_eq!(sout_c, sout_f);
        if let (Ok(_), Ok(exp)) = (rc, oracle) {
            assert_eq!(sws_c.candidates().len(), exp.len());
            for (g, e) in sws_c.candidates().zip(&exp) {
                assert_eq!(g.u_hat, e.u_hat.as_slice());
                assert_eq!(g.x_hat, e.x_hat.as_slice());
                assert_eq!(g.path_metric, e.pm);
            }
            for (a, b) in sws_c.candidates().zip(sws_f.candidates()) {
                assert_eq!(a.u_hat, b.u_hat);
                assert_eq!(a.x_hat, b.x_hat);
                assert_eq!(a.path_metric, b.path_metric);
            }
        }
    }
}

fn verify_sc_and_scl_f32(
    spec: &[FrozenSpec<'_>],
    tree: &PolarTree,
    ch: &[f32],
    rule: Rule,
    list_sizes: &[usize],
    strict_fast_eq: bool,
) {
    let oracle_in = ingest_f32(ch);
    let compiled_spec = compile_oracle_spec(spec);

    let oracle_sc = match rule {
        Rule::MinSum => run_oracle::<OracleF32<false>>(spec, 1, oracle_in.clone()),
        Rule::Exact => run_oracle::<OracleF32<true>>(spec, 1, oracle_in.clone()),
        _ => unreachable!(),
    };
    let dec_c = ScDecoder::new(tree, rule, Traversal::Canonical).unwrap();
    let dec_f = ScDecoder::new(tree, rule, Traversal::Fast).unwrap();
    let mut ws_c = dec_c.workspace::<f32>().unwrap();
    let mut ws_f = dec_f.workspace::<f32>().unwrap();
    let mut out_c = vec![0xA5u8; ch.len()];
    let mut out_f = vec![0xA5u8; ch.len()];
    let rc = dec_c.decode_into(ch, &mut ws_c, &mut out_c);
    let rf = dec_f.decode_into(ch, &mut ws_f, &mut out_f);

    match (rc, rf, oracle_sc) {
        (Ok(rep_c), Ok(rep_f), Ok(cands)) => {
            assert_eq!(out_c, cands[0].u_hat);
            assert!(metrics_match(rule, true, rep_c.path_metric, cands[0].pm));
            if strict_fast_eq || rule == Rule::Exact {
                assert_eq!(out_c, out_f);
                assert_eq!(rep_c, rep_f);
            } else {
                assert_eq!(out_c, out_f);
                assert!(metrics_match(
                    rule,
                    true,
                    rep_f.path_metric,
                    rep_c.path_metric
                ));
            }
        }
        (Err(ec), Err(ef), Err(eo)) => {
            assert_eq!(ec, eo);
            assert_eq!(ec, ef);
            assert_eq!(out_c, vec![0xA5u8; ch.len()]);
            assert_eq!(out_f, vec![0xA5u8; ch.len()]);
        }
        (a, b, c) => panic!("SC f32 {rule:?} mismatch: c={a:?} f={b:?} o={c:?}"),
    }

    for &l in list_sizes {
        let oracle = match rule {
            Rule::MinSum => run_oracle::<OracleF32<false>>(spec, l, oracle_in.clone()),
            Rule::Exact => run_oracle::<OracleF32<true>>(spec, l, oracle_in.clone()),
            _ => unreachable!(),
        };
        let sdec_c = SclDecoder::new(tree, l, rule, Traversal::Canonical).unwrap();
        let sdec_f = SclDecoder::new(tree, l, rule, Traversal::Fast).unwrap();
        let mut sws_c = sdec_c.workspace::<f32>().unwrap();
        let mut sws_f = sdec_f.workspace::<f32>().unwrap();
        let mut sout_c = vec![0x5Au8; ch.len()];
        let mut sout_f = vec![0x5Au8; ch.len()];
        let rc = sdec_c.decode_into(ch, &mut sws_c, &mut sout_c);
        let rf = sdec_f.decode_into(ch, &mut sws_f, &mut sout_f);

        match (rc, rf, oracle) {
            (Ok(rep_c), Ok(rep_f), Ok(exp)) => {
                assert_eq!(rep_c.surviving_paths, exp.len());
                assert_eq!(sout_c, exp[0].u_hat);
                assert_eq!(sws_c.candidates().len(), exp.len());
                for (g, e) in sws_c.candidates().zip(&exp) {
                    assert_eq!(g.u_hat, e.u_hat.as_slice());
                    assert_eq!(g.x_hat, e.x_hat.as_slice());
                    assert!(metrics_match(rule, true, g.path_metric, e.pm));
                    assert!(check_constraints(&compiled_spec, g.u_hat));
                }
                if strict_fast_eq || rule == Rule::Exact {
                    assert_eq!(sout_c, sout_f);
                    assert_eq!(rep_c, rep_f);
                    for (a, b) in sws_c.candidates().zip(sws_f.candidates()) {
                        assert_eq!(a.u_hat, b.u_hat);
                        assert_eq!(a.x_hat, b.x_hat);
                        assert_eq!(a.path_metric, b.path_metric);
                    }
                } else {
                    assert_eq!(sout_c, sout_f);
                    assert_eq!(rep_c.surviving_paths, rep_f.surviving_paths);
                    assert!(metrics_match(
                        rule,
                        true,
                        rep_f.path_metric,
                        rep_c.path_metric
                    ));
                }
            }
            (Err(ec), Err(ef), Err(eo)) => {
                assert_eq!(ec, eo);
                assert_eq!(ec, ef);
                assert_eq!(sout_c, vec![0x5Au8; ch.len()]);
                assert_eq!(sout_f, vec![0x5Au8; ch.len()]);
            }
            (a, b, c) => panic!("SCL f32 {rule:?} L={l} mismatch: c={a:?} f={b:?} o={c:?}"),
        }
    }
}

fn brute_force_all_feasible_codewords(
    spec: &[FrozenSpec<'_>],
    ch_f32: &[f32],
    rule: Rule,
) -> Vec<(f64, Vec<u8>, Vec<u8>)> {
    let n = spec.len();
    let compiled = compile_oracle_spec(spec);
    let canon = ingest_f32(ch_f32);
    let mut rows = Vec::new();
    for mask in 0..(1usize << n) {
        let mut u = Vec::with_capacity(n);
        for i in 0..n {
            u.push(u8::from(((mask >> i) & 1) != 0));
        }
        if !check_constraints(&compiled, &u) {
            continue;
        }
        let x = naive_polar_transform(&u);
        let mut pm = 0.0f64;
        for (&l, &xb) in canon.iter().zip(&x) {
            let abs_l = f64::from(l.abs());
            let hard = u8::from(l < 0.0);
            if xb != hard {
                pm += abs_l;
            }
            if rule == Rule::Exact {
                pm += (-abs_l).exp().ln_1p();
            }
        }
        rows.push((pm, u, x));
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    rows
}

fn make_tree_from_mask(n: usize, mask: usize, one_coset: bool) -> Vec<FrozenSpec<'static>> {
    (0..n)
        .map(|i| {
            if ((mask >> i) & 1) != 0 {
                FrozenSpec::Free
            } else if one_coset && i % 2 == 1 {
                FrozenSpec::FrozenOne
            } else {
                FrozenSpec::FrozenZero
            }
        })
        .collect()
}

#[test]
fn brute_force_map_marginals_and_full_list_theorem_n1_to_n8() {
    let n1_specs = [
        vec![FrozenSpec::Free],
        vec![FrozenSpec::FrozenZero],
        vec![FrozenSpec::FrozenOne],
    ];
    for spec in &n1_specs {
        let tree = PolarTree::new(spec).unwrap();
        let l_full = 1usize << tree.free_count();
        for &ch in &[[0.0f32], [1.25], [-0.75]] {
            for rule in [Rule::MinSum, Rule::Exact] {
                let bf = brute_force_all_feasible_codewords(spec, &ch, rule);
                let dec = SclDecoder::new(&tree, l_full, rule, Traversal::Fast).unwrap();
                let mut ws = dec.workspace::<f32>().unwrap();
                let mut out = [0u8; 1];
                let rep = dec.decode_into(&ch, &mut ws, &mut out).unwrap();
                assert_eq!(rep.surviving_paths, bf.len());
                assert_eq!(out.as_slice(), bf[0].1.as_slice());
                for (cand, (bf_pm, bf_u, bf_x)) in ws.candidates().zip(&bf) {
                    assert_eq!(cand.u_hat, bf_u.as_slice());
                    assert_eq!(cand.x_hat, bf_x.as_slice());
                    assert!((cand.path_metric.as_f64() - *bf_pm).abs() < 1.0e-12);
                }
            }
            verify_sc_and_scl_f32(spec, &tree, &ch, Rule::Exact, &[1, 2], true);
        }
    }

    // All 2^2 and 2^4 static masks + dynamic affine masks on N=4 and N=8.
    let mut specs_n2_n4: Vec<Vec<FrozenSpec<'static>>> = Vec::new();
    for mask in 0..(1usize << 2) {
        specs_n2_n4.push(make_tree_from_mask(2, mask, false));
    }
    for mask in 0..(1usize << 4) {
        specs_n2_n4.push(make_tree_from_mask(4, mask, false));
    }
    specs_n2_n4.push(vec![
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: true,
            dependencies: &[0],
        },
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: false,
            dependencies: &[0, 2],
        },
    ]);

    for spec in &specs_n2_n4 {
        let tree = PolarTree::new(spec).unwrap();
        let l_full = 1usize << tree.free_count();
        let ch: Vec<f32> = if spec.len() == 2 {
            vec![0.35, -1.4]
        } else {
            vec![0.4, -1.1, 2.25, -0.6]
        };
        for rule in [Rule::MinSum, Rule::Exact] {
            let bf = brute_force_all_feasible_codewords(spec, &ch, rule);
            for trav in [Traversal::Canonical, Traversal::Fast] {
                let dec = SclDecoder::new(&tree, l_full, rule, trav).unwrap();
                let mut ws = dec.workspace::<f32>().unwrap();
                let mut out = vec![0u8; spec.len()];
                let rep = dec.decode_into(&ch, &mut ws, &mut out).unwrap();
                assert_eq!(rep.surviving_paths, bf.len());
                assert_eq!(out, bf[0].1);
                for (cand, (bf_pm, bf_u, bf_x)) in ws.candidates().zip(&bf) {
                    assert_eq!(cand.u_hat, bf_u.as_slice());
                    assert_eq!(cand.x_hat, bf_x.as_slice());
                    assert!((cand.path_metric.as_f64() - *bf_pm).abs() < 1.0e-5);
                }
            }
        }
    }

    // N = 8 full-list theorem + exact posterior marginals (including unconstrained K=8 -> sum=1.0).
    let n8_specs = [
        vec![FrozenSpec::Free; 8],
        vec![
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ],
        vec![
            FrozenSpec::FrozenOne,
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Affine {
                constant: true,
                dependencies: &[0, 2],
            },
            FrozenSpec::Free,
            FrozenSpec::Affine {
                constant: false,
                dependencies: &[1, 2, 3, 5],
            },
            FrozenSpec::Free,
        ],
    ];
    let ch_n8 = [1.2f32, -0.7, 0.3, 2.1, -1.8, 0.0, 0.9, -0.4];
    for spec in &n8_specs {
        let tree = PolarTree::new(spec).unwrap();
        let l_full = 1usize << tree.free_count();
        for rule in [Rule::MinSum, Rule::Exact] {
            let bf = brute_force_all_feasible_codewords(spec, &ch_n8, rule);
            let dec = SclDecoder::new(&tree, l_full, rule, Traversal::Fast).unwrap();
            let mut ws = dec.workspace::<f32>().unwrap();
            let mut out = [0u8; 8];
            let rep = dec.decode_into(&ch_n8, &mut ws, &mut out).unwrap();
            assert_eq!(rep.surviving_paths, bf.len());
            assert!((rep.path_metric.as_f64() - bf[0].0).abs() < 1.0e-5);
            if bf.len() > 1 && (bf[1].0 - bf[0].0).abs() > 1.0e-5 {
                assert_eq!(out.as_slice(), bf[0].1.as_slice());
            } else {
                let win_bf = bf
                    .iter()
                    .find(|(_, u, _)| u.as_slice() == out.as_slice())
                    .expect("winning u_hat must be feasible");
                assert!((win_bf.0 - bf[0].0).abs() <= 1.0e-5);
            }

            // Verify monotonic candidate order, strict index match away from `f32` ties,
            // and exact bijection with the brute-force feasible codebook.
            let mut got_rows: Vec<(Vec<u8>, Vec<u8>, f64)> = Vec::with_capacity(bf.len());
            let mut prev_pm = -1.0f64;
            for (idx, (cand, (bf_pm, bf_u, bf_x))) in ws.candidates().zip(&bf).enumerate() {
                let pm = cand.path_metric.as_f64();
                assert!(pm >= prev_pm);
                prev_pm = pm;
                let near_prev = idx > 0 && (bf_pm - bf[idx - 1].0).abs() <= 1.0e-5;
                let near_next = idx + 1 < bf.len() && (bf[idx + 1].0 - bf_pm).abs() <= 1.0e-5;
                if !near_prev && !near_next {
                    assert_eq!(cand.u_hat, bf_u.as_slice());
                    assert_eq!(cand.x_hat, bf_x.as_slice());
                    assert!((pm - *bf_pm).abs() < 1.0e-5);
                }
                got_rows.push((cand.u_hat.to_vec(), cand.x_hat.to_vec(), pm));
            }
            let mut got_by_u = got_rows.clone();
            got_by_u.sort_by(|a, b| a.0.cmp(&b.0));
            let mut bf_by_u = bf.clone();
            bf_by_u.sort_by(|a, b| a.1.cmp(&b.1));
            for ((gu, gx, gpm), (bpm, bu, bx)) in got_by_u.iter().zip(&bf_by_u) {
                assert_eq!(gu, bu);
                assert_eq!(gx, bx);
                assert!((gpm - bpm).abs() < 1.0e-5);
            }

            if rule == Rule::Exact {
                let sum_scl: f64 = ws
                    .candidates()
                    .map(|c| (-c.path_metric.as_f64()).exp())
                    .sum();
                let sum_bf: f64 = bf.iter().map(|(pm, _, _)| (-*pm).exp()).sum();
                assert!((sum_scl - sum_bf).abs() < 1.0e-5);
                if tree.free_count() == 8 && tree.dynamic_count() == 0 {
                    assert!((sum_scl - 1.0).abs() < 1.0e-5);
                }
                for bit in 0..8 {
                    let marg_scl: f64 = ws
                        .candidates()
                        .filter(|c| c.u_hat[bit] == 0)
                        .map(|c| (-c.path_metric.as_f64()).exp())
                        .sum::<f64>()
                        / sum_scl;
                    let marg_bf: f64 = bf
                        .iter()
                        .filter(|(_, u, _)| u[bit] == 0)
                        .map(|(pm, _, _)| (-*pm).exp())
                        .sum::<f64>()
                        / sum_bf;
                    assert!((marg_scl - marg_bf).abs() < 1.0e-5);
                }
            }
        }
    }
}

#[test]
fn exhaustive_fast_vs_canonical_and_oracle_n1_n2_n4() {
    let ch1_i8 = [[0i8], [5], [-5]];
    let ch1_i16 = [[0i16], [400], [-400]];
    let ch1_f32 = [[0.0f32], [2.5], [-2.5]];
    for mask in 0..(1usize << 1) {
        let spec = make_tree_from_mask(1, mask, false);
        let tree = PolarTree::new(&spec).unwrap();
        for ch in &ch1_i8 {
            verify_sc_and_scl_i8(&spec, &tree, ch, &[1, 2]);
        }
        for ch in &ch1_i16 {
            verify_sc_and_scl_i16(&spec, &tree, ch, &[1, 2]);
        }
        for ch in &ch1_f32 {
            verify_sc_and_scl_f32(&spec, &tree, ch, Rule::MinSum, &[1, 2], true);
            verify_sc_and_scl_f32(&spec, &tree, ch, Rule::Exact, &[1, 2], true);
        }
    }

    let ch2_i8 = [[0i8, 0], [3, -3], [-4, 2], [0, -5]];
    let ch2_i16 = [[0i16, 0], [300, -300], [-400, 200]];
    let ch2_f32 = [[0.0f32, 0.0], [3.0, -3.0], [-4.5, 2.25]];
    for mask in 0..(1usize << 2) {
        for &coset in &[false, true] {
            let spec = make_tree_from_mask(2, mask, coset);
            let tree = PolarTree::new(&spec).unwrap();
            for ch in &ch2_i8 {
                verify_sc_and_scl_i8(&spec, &tree, ch, &[1, 2, 4]);
            }
            for ch in &ch2_i16 {
                verify_sc_and_scl_i16(&spec, &tree, ch, &[1, 2, 4]);
            }
            for ch in &ch2_f32 {
                verify_sc_and_scl_f32(&spec, &tree, ch, Rule::MinSum, &[1, 2, 4], true);
                verify_sc_and_scl_f32(&spec, &tree, ch, Rule::Exact, &[1, 2, 4], true);
            }
        }
    }

    let ch4_i8 = [
        [0i8, 0, 0, 0],
        [3, -3, 3, -3],
        [-1, -1, -1, 10],
        [4, -2, 7, -5],
    ];
    let ch4_i16 = [[0i16, 0, 0, 0], [300, -300, 300, -300], [40, -20, 70, -50]];
    let ch4_f32 = [
        [0.0f32, 0.0, 0.0, 0.0],
        [3.0, -3.0, 3.0, -3.0],
        [-1.0, -1.0, -1.0, 10.0],
        [4.0, -2.5, 7.25, -5.0],
    ];
    for mask in 0..(1usize << 4) {
        for &coset in &[false, true] {
            let spec = make_tree_from_mask(4, mask, coset);
            let tree = PolarTree::new(&spec).unwrap();
            for ch in &ch4_i8 {
                verify_sc_and_scl_i8(&spec, &tree, ch, &[1, 2, 4, 8]);
            }
            for ch in &ch4_i16 {
                verify_sc_and_scl_i16(&spec, &tree, ch, &[1, 2, 4, 8]);
            }
            for ch in &ch4_f32 {
                verify_sc_and_scl_f32(&spec, &tree, ch, Rule::MinSum, &[1, 2, 4, 8], true);
                verify_sc_and_scl_f32(&spec, &tree, ch, Rule::Exact, &[1, 2, 4, 8], true);
            }
        }
    }
}

#[test]
fn large_n_static_coset_ties_and_repeated_magnitudes() {
    let mut rng = SplitMix64(0x9e37_79b9_0123_4567);

    for &n in &[16usize, 32, 64, 128] {
        // Mixed Rate0 / Rep / SPC / Rate1 mask with nonzero frozen coset.
        let mut spec_mixed = vec![FrozenSpec::Free; n];
        for (i, item) in spec_mixed.iter_mut().enumerate() {
            let block = i / (n / 4);
            let local = i % (n / 4);
            *item = match block {
                0 => {
                    if i % 3 == 0 {
                        FrozenSpec::FrozenOne
                    } else {
                        FrozenSpec::FrozenZero
                    }
                }
                1 => {
                    if local + 1 < n / 4 {
                        if i % 2 == 0 {
                            FrozenSpec::FrozenZero
                        } else {
                            FrozenSpec::FrozenOne
                        }
                    } else {
                        FrozenSpec::Free
                    }
                }
                2 => {
                    if local == 0 {
                        FrozenSpec::FrozenOne
                    } else {
                        FrozenSpec::Free
                    }
                }
                _ => FrozenSpec::Free,
            };
        }
        let tree = PolarTree::new(&spec_mixed).unwrap();

        let zeros_i8 = vec![0i8; n];
        let rep_i8: Vec<i8> = (0..n).map(|i| if i % 2 == 0 { 5 } else { -5 }).collect();
        let rand_i8: Vec<i8> = (0..n).map(|_| rng.next_i8(32)).collect();
        for ch in [&zeros_i8, &rep_i8, &rand_i8] {
            verify_sc_and_scl_i8(&spec_mixed, &tree, ch, &[1, 4, 8]);
        }

        let rep_i16: Vec<i16> = (0..n)
            .map(|i| if i % 3 == 0 { -250 } else { 250 })
            .collect();
        let rand_i16: Vec<i16> = (0..n).map(|_| rng.next_i16(2000)).collect();
        for ch in [&rep_i16, &rand_i16] {
            verify_sc_and_scl_i16(&spec_mixed, &tree, ch, &[1, 4, 8]);
        }

        // Dyadic f32 guarantees exact arithmetic without intermediate rounding drift.
        let zeros_f32 = vec![0.0f32; n];
        let dyadic_f32: Vec<f32> = (0..n).map(|_| f32::from(rng.next_i8(24)) * 0.25).collect();
        for ch in [&zeros_f32, &dyadic_f32] {
            verify_sc_and_scl_f32(&spec_mixed, &tree, ch, Rule::MinSum, &[1, 4, 8], true);
            verify_sc_and_scl_f32(&spec_mixed, &tree, ch, Rule::Exact, &[1, 4, 8], true);
        }
    }
}

#[test]
fn regression_unclipped_f32_min_sum() {
    let ch4 = [-50.0f32, 35.0, -40.0, 35.0];
    for mask in 0..(1usize << 4) {
        let spec = make_tree_from_mask(4, mask, false);
        let tree = PolarTree::new(&spec).unwrap();
        verify_sc_and_scl_f32(&spec, &tree, &ch4, Rule::MinSum, &[1, 2, 4, 8], true);
    }

    let ch2 = [-50.0f32, -40.0];
    for mask in 0..(1usize << 2) {
        let spec = make_tree_from_mask(2, mask, false);
        let tree = PolarTree::new(&spec).unwrap();
        verify_sc_and_scl_f32(&spec, &tree, &ch2, Rule::MinSum, &[1, 2, 4], true);
    }

    // Large magnitudes exceeding ±63 and ±16383 remain unclipped in f32 MinSum g-steps.
    let spec2 = [FrozenSpec::FrozenZero, FrozenSpec::Free];
    let tree2 = PolarTree::new(&spec2).unwrap();
    verify_sc_and_scl_f32(
        &spec2,
        &tree2,
        &[800_000.0f32, -900_000.0],
        Rule::MinSum,
        &[1, 2],
        true,
    );
}

#[test]
fn regression_exact_spc_and_rate1_counterexamples() {
    // Exact SPC counterexample: canonical recursion diverges from root hard-flip SPC.
    let spec_spc = [
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let tree_spc = PolarTree::new(&spec_spc).unwrap();
    let ch_spc = [-1.0f32, 1.1, 10.0, 1.2];
    verify_sc_and_scl_f32(
        &spec_spc,
        &tree_spc,
        &ch_spc,
        Rule::Exact,
        &[1, 2, 4, 8],
        true,
    );

    let dec_spc = ScDecoder::new(&tree_spc, Rule::Exact, Traversal::Fast).unwrap();
    let mut ws_spc = dec_spc.workspace::<f32>().unwrap();
    let mut out_spc = [0u8; 4];
    dec_spc
        .decode_into(&ch_spc, &mut ws_spc, &mut out_spc)
        .unwrap();
    assert_eq!(ws_spc.x_hat(), Some([1u8, 1, 0, 0].as_slice()));

    // Exact Rate-1 counterexample: L=2 canonical pruning discards (1,0) at u1 in favor of (1,1).
    let spec_rate1 = [FrozenSpec::Free; 4];
    let tree_rate1 = PolarTree::new(&spec_rate1).unwrap();
    let ch_rate1 = [1.0f32, 1.1, 10.0, 1.2];
    verify_sc_and_scl_f32(
        &spec_rate1,
        &tree_rate1,
        &ch_rate1,
        Rule::Exact,
        &[1, 2, 4, 8, 16],
        true,
    );

    let scl2 = SclDecoder::new(&tree_rate1, 2, Rule::Exact, Traversal::Fast).unwrap();
    let mut ws2 = scl2.workspace::<f32>().unwrap();
    let mut out2 = [0u8; 4];
    scl2.decode_into(&ch_rate1, &mut ws2, &mut out2).unwrap();
    let cands2: Vec<_> = ws2.candidates().collect();
    assert_eq!(cands2.len(), 2);
    assert_eq!(cands2[0].x_hat, &[0u8, 0, 0, 0]);
    assert_eq!(cands2[1].x_hat, &[0u8, 1, 0, 0]);
}

#[test]
fn regression_exact_pm_cross_parent_normalizer() {
    let spec2 = [FrozenSpec::Free, FrozenSpec::Free];
    let tree2 = PolarTree::new(&spec2).unwrap();
    let dec = SclDecoder::new(&tree2, 4, Rule::Exact, Traversal::Fast).unwrap();
    let mut ws_zero = dec.workspace::<f32>().unwrap();
    let mut ws_strong = dec.workspace::<f32>().unwrap();
    let mut out = [0u8; 2];

    let rep_zero = dec
        .decode_into(&[0.0f32, 0.0], &mut ws_zero, &mut out)
        .unwrap();
    let rep_strong = dec
        .decode_into(&[0.1f32, 10.0], &mut ws_strong, &mut out)
        .unwrap();

    // (0.0, 0.0) has PM = 2 * ln(2); (0.1, 10.0) winning path has PM = sp(0.1) + sp(10.0).
    let expected_zero = 2.0 * core::f64::consts::LN_2;
    let expected_strong =
        (-f64::from(0.1_f32)).exp().ln_1p() + (-f64::from(10.0_f32)).exp().ln_1p();
    assert!((rep_zero.path_metric.as_f64() - expected_zero).abs() < 1.0e-6);
    assert!((rep_strong.path_metric.as_f64() - expected_strong).abs() < 1.0e-6);
    assert!(rep_strong.path_metric.as_f64() < rep_zero.path_metric.as_f64());

    // Single N=4 decode where surviving parents see right-half (0.0, 0.0) vs (0.1, 10.0).
    let spec4 = [FrozenSpec::Free; 4];
    let tree4 = PolarTree::new(&spec4).unwrap();
    let ch4 = [-0.05f32, -5.0, 0.05, 5.0];
    verify_sc_and_scl_f32(&spec4, &tree4, &ch4, Rule::Exact, &[2, 4, 8, 16], true);
}

#[test]
fn regression_odd_parity_spc_min_tie_canonical_fallback() {
    let spec_even = [
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let spec_odd = [
        FrozenSpec::FrozenOne,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let tree_even = PolarTree::new(&spec_even).unwrap();
    let tree_odd = PolarTree::new(&spec_odd).unwrap();

    let ch_i8 = [-1i8, -1, -1, 10];
    let ch_i16 = [-1i16, -1, -1, 10];
    let ch_f32 = [-1.0f32, -1.0, -1.0, 10.0];
    verify_sc_and_scl_i8(&spec_even, &tree_even, &ch_i8, &[1, 2, 3, 4, 8]);
    verify_sc_and_scl_i16(&spec_even, &tree_even, &ch_i16, &[1, 2, 3, 4, 8]);
    verify_sc_and_scl_f32(
        &spec_even,
        &tree_even,
        &ch_f32,
        Rule::MinSum,
        &[1, 2, 3, 4, 8],
        true,
    );

    let ch_odd_i8 = [1i8, -1, -1, 10];
    let ch_odd_f32 = [1.0f32, -1.0, -1.0, 10.0];
    verify_sc_and_scl_i8(&spec_odd, &tree_odd, &ch_odd_i8, &[1, 2, 3, 4, 8]);
    verify_sc_and_scl_f32(
        &spec_odd,
        &tree_odd,
        &ch_odd_f32,
        Rule::MinSum,
        &[1, 2, 3, 4, 8],
        true,
    );
}

#[test]
fn dynamic_affine_empty_pc_pac_and_multi_chunk_needs_u_update() {
    // Empty affine dependencies canonicalize identically to static FrozenZero / FrozenOne.
    let spec_empty_dyn = [
        FrozenSpec::Affine {
            constant: false,
            dependencies: &[],
        },
        FrozenSpec::Affine {
            constant: true,
            dependencies: &[],
        },
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: false,
            dependencies: &[],
        },
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let spec_static = [
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenOne,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let tree_ed = PolarTree::new(&spec_empty_dyn).unwrap();
    let tree_st = PolarTree::new(&spec_static).unwrap();
    assert!(!tree_ed.has_dynamic());
    assert_eq!(tree_ed.dynamic_count(), 0);
    assert_eq!(tree_ed, tree_st);

    // Causal PAC-like inverse + parity-check Polar on N=32.
    let mut spec_pac = vec![FrozenSpec::Free; 32];
    let pac_deps_7 = [3usize, 5];
    let pac_deps_11 = [3usize, 6, 7, 9];
    let pac_deps_19 = [5usize, 7, 10, 11, 14, 17];
    let pac_deps_28 = [11usize, 14, 19, 23, 27];
    for &idx in &[0usize, 1, 2, 4, 8, 16] {
        spec_pac[idx] = FrozenSpec::FrozenZero;
    }
    spec_pac[7] = FrozenSpec::Affine {
        constant: false,
        dependencies: &pac_deps_7,
    };
    spec_pac[11] = FrozenSpec::Affine {
        constant: true,
        dependencies: &pac_deps_11,
    };
    spec_pac[19] = FrozenSpec::Affine {
        constant: false,
        dependencies: &pac_deps_19,
    };
    spec_pac[28] = FrozenSpec::Affine {
        constant: true,
        dependencies: &pac_deps_28,
    };
    let tree_pac = PolarTree::new(&spec_pac).unwrap();
    assert!(tree_pac.has_dynamic());
    assert_eq!(tree_pac.dynamic_count(), 4);

    let mut rng = SplitMix64(0x5041_435f_504f_4c41);
    let ch_pac_i8: Vec<i8> = (0..32).map(|_| rng.next_i8(20)).collect();
    let ch_pac_f32: Vec<f32> = (0..32).map(|_| f32::from(rng.next_i8(20)) * 0.25).collect();
    verify_sc_and_scl_i8(&spec_pac, &tree_pac, &ch_pac_i8, &[1, 4, 8, 16]);
    verify_sc_and_scl_f32(
        &spec_pac,
        &tree_pac,
        &ch_pac_f32,
        Rule::MinSum,
        &[1, 4, 8],
        true,
    );
    verify_sc_and_scl_f32(
        &spec_pac,
        &tree_pac,
        &ch_pac_f32,
        Rule::Exact,
        &[1, 4, 8],
        true,
    );

    // N = 256 spanning four 64-byte u chunks with Rate0(32), Rep(32), Spc(32), Rate1(32)
    // all having needs_u_update = true and feeding downstream dynamic Affine equations.
    let mut spec_256 = vec![FrozenSpec::Free; 256];
    for (i, slot) in spec_256.iter_mut().enumerate().take(32) {
        *slot = if i % 5 == 0 {
            FrozenSpec::FrozenOne
        } else {
            FrozenSpec::FrozenZero
        };
    }
    for (i, slot) in spec_256.iter_mut().enumerate().take(63).skip(32) {
        *slot = if i % 2 == 0 {
            FrozenSpec::FrozenZero
        } else {
            FrozenSpec::FrozenOne
        };
    }
    spec_256[64] = FrozenSpec::FrozenOne; // [64..96] -> Spc(32) parity=1
    // [96..128] -> Rate1(32)
    let deps_128 = [3usize, 19, 40, 63, 64, 77, 95, 96, 111, 127];
    let deps_195 = [15usize, 63, 88, 120, 128, 160, 191];
    let deps_240 = [31usize, 64, 96, 128, 195, 220];
    spec_256[128] = FrozenSpec::Affine {
        constant: true,
        dependencies: &deps_128,
    };
    spec_256[195] = FrozenSpec::Affine {
        constant: false,
        dependencies: &deps_195,
    };
    spec_256[240] = FrozenSpec::Affine {
        constant: true,
        dependencies: &deps_240,
    };
    let tree_256 = PolarTree::new(&spec_256).unwrap();

    let ch_256_i8: Vec<i8> = (0..256).map(|_| rng.next_i8(15)).collect();
    let ch_256_i16: Vec<i16> = (0..256).map(|_| rng.next_i16(300)).collect();
    let ch_256_f32: Vec<f32> = (0..256)
        .map(|_| f32::from(rng.next_i8(15)) * 0.25)
        .collect();
    verify_sc_and_scl_i8(&spec_256, &tree_256, &ch_256_i8, &[1, 4, 8, 16]);
    verify_sc_and_scl_i16(&spec_256, &tree_256, &ch_256_i16, &[1, 4, 8]);
    verify_sc_and_scl_f32(
        &spec_256,
        &tree_256,
        &ch_256_f32,
        Rule::MinSum,
        &[1, 4, 8],
        true,
    );
    verify_sc_and_scl_f32(
        &spec_256,
        &tree_256,
        &ch_256_f32,
        Rule::Exact,
        &[1, 4, 8],
        true,
    );

    // Spc(128) at [0..128] spanning two 64-byte chunks via write_u_slice.
    let mut spec_span = vec![FrozenSpec::Free; 256];
    spec_span[0] = FrozenSpec::FrozenZero;
    let deps_span = [0usize, 63, 64, 127];
    spec_span[130] = FrozenSpec::Affine {
        constant: false,
        dependencies: &deps_span,
    };
    let tree_span = PolarTree::new(&spec_span).unwrap();
    verify_sc_and_scl_i8(&spec_span, &tree_span, &ch_256_i8, &[1, 4, 8]);
}

#[test]
fn lazy_copy_stress_sentinels_and_transactional_recovery() {
    let mut spec = vec![FrozenSpec::Free; 256];
    for (i, slot) in spec.iter_mut().enumerate().take(16) {
        *slot = if i % 4 == 0 {
            FrozenSpec::FrozenOne
        } else {
            FrozenSpec::FrozenZero
        };
    }
    let deps_70 = [4usize, 15, 25, 63];
    let deps_140 = [25usize, 63, 70, 100, 129];
    let deps_210 = [70usize, 140, 180, 200];
    spec[70] = FrozenSpec::Affine {
        constant: true,
        dependencies: &deps_70,
    };
    spec[140] = FrozenSpec::Affine {
        constant: false,
        dependencies: &deps_140,
    };
    spec[210] = FrozenSpec::Affine {
        constant: true,
        dependencies: &deps_210,
    };
    let tree = PolarTree::new(&spec).unwrap();

    // Heavy tie + fork + clone stress across L in {1, 2, 3, 4, 7, 8, 16, 32}.
    let mut ch_stress = vec![0i8; 256];
    for (i, slot) in ch_stress.iter_mut().enumerate() {
        *slot = match i % 7 {
            0 | 1 => 0,
            2 => 127,
            3 => -127,
            4 => 2,
            5 => -2,
            _ => 1,
        };
    }
    // Keep frozen block [0..16] feasible by setting finite values there.
    for slot in ch_stress.iter_mut().take(16) {
        *slot = 3;
    }
    // Also remove sentinel collisions on right-half positions by keeping selective sentinels.
    for (i, slot) in ch_stress.iter_mut().enumerate().skip(16) {
        if i % 16 != 0 && (*slot == 127 || *slot == -127) {
            *slot = 0;
        }
    }
    verify_sc_and_scl_i8(&spec, &tree, &ch_stress, &[1, 2, 3, 4, 7, 8, 16, 32]);

    // Partial path death at internal g-step: some paths collide on ±INF while others survive.
    let spec_death = [
        FrozenSpec::Free,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let tree_death = PolarTree::new(&spec_death).unwrap();
    let ch_death = [127i8, 0, 0, 0, -127, 0, 2, -3];
    verify_sc_and_scl_i8(&spec_death, &tree_death, &ch_death, &[1, 2, 4, 8]);

    // Contradictory ±INFINITY triggers EmptySupport transactionally and allows clean reuse.
    let spec_small = [
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenZero,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let tree_small = PolarTree::new(&spec_small).unwrap();
    let valid_f32 = [3.0f32, 2.0, -1.0, 4.0, 2.5, -1.5, 0.5, 3.5];
    let bad_f32 = [
        f32::INFINITY,
        f32::INFINITY,
        1.0,
        1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0,
        1.0,
    ];

    for trav in [Traversal::Canonical, Traversal::Fast] {
        let sc = ScDecoder::new(&tree_small, Rule::MinSum, trav).unwrap();
        let mut sc_ws = sc.workspace::<f32>().unwrap();
        let mut sc_out = [0u8; 8];
        sc.decode_into(&valid_f32, &mut sc_ws, &mut sc_out).unwrap();
        assert!(sc_ws.u_hat().is_some());
        assert!(sc_ws.x_hat().is_some());

        sc_out = [0xC3u8; 8];
        let err = sc
            .decode_into(&bad_f32, &mut sc_ws, &mut sc_out)
            .unwrap_err();
        assert_eq!(err, Error::EmptySupport { bit: 2 });
        assert_eq!(sc_out, [0xC3u8; 8]);
        assert_eq!(sc_ws.u_hat(), None);
        assert_eq!(sc_ws.x_hat(), None);

        // Clean reuse after EmptySupport
        let mut sc_reuse = [0u8; 8];
        let rep = sc
            .decode_into(&valid_f32, &mut sc_ws, &mut sc_reuse)
            .unwrap();
        assert_eq!(rep.surviving_paths, 1);
        assert!(sc_ws.u_hat().is_some());

        let scl = SclDecoder::new(&tree_small, 8, Rule::MinSum, trav).unwrap();
        let mut scl_ws = scl.workspace::<f32>().unwrap();
        let mut scl_out = [0u8; 8];
        scl.decode_into(&valid_f32, &mut scl_ws, &mut scl_out)
            .unwrap();
        assert!(scl_ws.candidates().len() > 0);

        scl_out = [0x3Cu8; 8];
        let serr = scl
            .decode_into(&bad_f32, &mut scl_ws, &mut scl_out)
            .unwrap_err();
        assert_eq!(serr, Error::EmptySupport { bit: 2 });
        assert_eq!(scl_out, [0x3Cu8; 8]);
        assert_eq!(scl_ws.candidates().len(), 0);

        let mut scl_reuse = [0u8; 8];
        let srep = scl
            .decode_into(&valid_f32, &mut scl_ws, &mut scl_reuse)
            .unwrap();
        assert!(srep.surviving_paths > 0);
        assert_eq!(
            scl_reuse.as_slice(),
            scl_out_expected(&scl, &valid_f32).as_slice()
        );
    }
}

fn scl_out_expected(dec: &SclDecoder<'_>, ch: &[f32]) -> Vec<u8> {
    let mut ws = dec.workspace::<f32>().unwrap();
    let mut out = vec![0u8; ch.len()];
    dec.decode_into(ch, &mut ws, &mut out).unwrap();
    out
}

#[test]
fn outer_check_selection_and_batch_transactional_and_parallel() {
    let spec = [
        FrozenSpec::FrozenZero,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Affine {
            constant: false,
            dependencies: &[1, 2],
        },
        FrozenSpec::Free,
        FrozenSpec::Free,
        FrozenSpec::Free,
    ];
    let tree = PolarTree::new(&spec).unwrap();
    let dec = SclDecoder::new(&tree, 8, Rule::Exact, Traversal::Fast).unwrap();
    let mut ws = dec.workspace::<f32>().unwrap();

    // Construct channel where rank 0 & rank 1 violate even parity on u_hat,
    // while rank 2 (u_rank2) satisfies all tree constraints and even parity.
    let u_bad = [0u8, 1, 0, 1, 1, 1, 1, 0];
    let u_rank2 = [0u8, 0, 0, 1, 0, 0, 1, 0];
    let mut x_bad = u_bad;
    polar_transform_in_place(&mut x_bad);
    let mags = [5.0f32, 2.0, 15.0, 15.0, 2.0, 5.0, 15.0, 15.0];
    let ch: [f32; 8] = core::array::from_fn(|i| if x_bad[i] == 0 { mags[i] } else { -mags[i] });

    let mut out = [0xAAu8; 8];
    let rejected = dec
        .decode_with_into(&ch, &mut ws, &mut out, |_| false)
        .unwrap();
    assert!(rejected.is_none());
    assert_eq!(out, [0xAAu8; 8]);
    assert_eq!(ws.candidates().len(), 8);

    let accepted = dec
        .decode_with_into(&ch, &mut ws, &mut out, |cand| {
            cand.u_hat.iter().fold(0u8, |acc, &b| acc ^ b) == 0
        })
        .unwrap()
        .unwrap();
    assert_eq!(accepted.selected_rank, 2);
    let chosen = ws.candidates().nth(accepted.selected_rank).unwrap();
    assert_eq!(out, chosen.u_hat);
    assert_eq!(accepted.path_metric, chosen.path_metric);
    assert_eq!(out, u_rank2);

    // Sequential SC and SCL batches with mixed valid + EmptySupport frames.
    let sc = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut sc_ws = vec![sc.workspace::<f32>().unwrap(); 3];
    let mut sc_out = vec![0x77u8; 24];
    let mut sc_res: Vec<Result<DecodeReport, Error>> = vec![Err(Error::UnsupportedRule); 3];
    let mut channels = Vec::with_capacity(24);
    channels.extend_from_slice(&[2.0f32, 3.0, -1.0, 4.0, 1.5, -2.5, 0.5, 3.0]);
    channels.extend_from_slice(&[
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
        f32::INFINITY,
    ]);
    channels.extend_from_slice(&[-1.0f32, 2.0, 3.0, -4.0, 1.0, 1.5, -2.0, 2.5]);

    sc_decode_batch_into(&sc, &channels, &mut sc_ws, &mut sc_out, &mut sc_res);
    assert!(sc_res[0].is_ok());
    assert!(matches!(sc_res[1], Err(Error::EmptySupport { .. })));
    assert_eq!(&sc_out[8..16], &[0x77u8; 8]);
    assert_eq!(sc_ws[1].u_hat(), None);
    assert!(sc_res[2].is_ok());

    let scl_ms = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_ws = scl_ms.workspace::<f32>().unwrap();
    let mut scl_out = vec![0x66u8; 24];
    let mut scl_res: Vec<Result<DecodeReport, Error>> = vec![Err(Error::UnsupportedRule); 3];
    scl_decode_batch_into(&scl_ms, &channels, &mut scl_ws, &mut scl_out, &mut scl_res);
    assert!(scl_res[0].is_ok());
    assert!(matches!(scl_res[1], Err(Error::EmptySupport { .. })));
    assert_eq!(&scl_out[8..16], &[0x66u8; 8]);
    assert!(scl_res[2].is_ok());

    #[cfg(feature = "parallel")]
    {
        let mut sc_par_ws = vec![sc.workspace::<f32>().unwrap(); 3];
        let mut sc_par_out = vec![0x77u8; 24];
        let mut sc_par_res: Vec<Result<DecodeReport, Error>> = vec![Err(Error::UnsupportedRule); 3];
        sc_decode_batch_par_into(
            &sc,
            &channels,
            &mut sc_par_ws,
            &mut sc_par_out,
            &mut sc_par_res,
        );
        assert_eq!(sc_par_res, sc_res);
        assert_eq!(sc_par_out, sc_out);

        let mut scl_par_out = vec![0x66u8; 24];
        let mut scl_par_res: Vec<Result<DecodeReport, Error>> =
            vec![Err(Error::UnsupportedRule); 3];
        scl_decode_batch_par_into(&scl_ms, &channels, &mut scl_par_out, &mut scl_par_res).unwrap();
        assert_eq!(scl_par_res, scl_res);
        assert_eq!(scl_par_out, scl_out);
    }
}

#[test]
fn type1_to_type5_and_heavy_tie_i8_match_canonical_and_oracle() {
    // Explicit Type-I..V trees with both zero and nonzero static prefixes.
    let type_specs: Vec<(&str, Vec<FrozenSpec<'static>>)> = vec![
        // Type-I (M=4, 8): (Static^{M-2}, Free^2)
        (
            "type1_m4_z",
            vec![
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        (
            "type1_m4_nz",
            vec![
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        (
            "type1_m8_nz",
            vec![
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        // Type-II (M=8): (Static^{M-3}, Free^3)
        (
            "type2_m8_z",
            vec![
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        (
            "type2_m8_nz",
            vec![
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenOne,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        // Type-III (M=8): (Static^2, Free^{M-2})
        (
            "type3_m8_z",
            vec![
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        (
            "type3_m8_nz",
            vec![
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        // Type-IV (M=8): (Static^3, Free^{M-3})
        (
            "type4_m8_z",
            vec![
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        (
            "type4_m8_nz",
            vec![
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        // Type-V (M=8): (Static^{M-4}, Free^4)
        (
            "type5_m8_z",
            vec![
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        (
            "type5_m8_nz",
            vec![
                FrozenSpec::FrozenZero,
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenOne,
                FrozenSpec::FrozenZero,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
                FrozenSpec::Free,
            ],
        ),
        // Larger Type-I..V (M=16) embedded in N=32 alongside dynamic affine refs.
        ("mixed32_dyn", {
            let mut s = vec![FrozenSpec::Free; 32];
            // [0..8]: Type-II with nonzero prefix feeding Affine at 16
            s[0] = FrozenSpec::FrozenOne;
            s[1] = FrozenSpec::FrozenZero;
            s[2] = FrozenSpec::FrozenOne;
            s[3] = FrozenSpec::FrozenZero;
            s[4] = FrozenSpec::FrozenZero;
            // [8..16]: Type-V
            s[8] = FrozenSpec::FrozenZero;
            s[9] = FrozenSpec::FrozenOne;
            s[10] = FrozenSpec::FrozenZero;
            s[11] = FrozenSpec::FrozenZero;
            // [16..24]: Dynamic affine check referencing leaves in [0..16]
            s[16] = FrozenSpec::Affine {
                constant: true,
                dependencies: &[2, 6, 13],
            };
            // [24..32]: Type-III
            s[24] = FrozenSpec::FrozenOne;
            s[25] = FrozenSpec::FrozenZero;
            s
        }),
    ];

    let mut rng = SplitMix64(0x9a3c_1f7b_2244_88dd);
    for (name, spec) in &type_specs {
        let tree = PolarTree::new(spec).unwrap();
        let n = tree.len();
        let sc_c = ScDecoder::new(&tree, Rule::MinSum, Traversal::Canonical).unwrap();
        let sc_f = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws_sc_c = sc_c.workspace::<i8>().unwrap();
        let mut ws_sc_f = sc_f.workspace::<i8>().unwrap();
        let mut uc = vec![0u8; n];
        let mut uf = vec![0u8; n];

        for trial in 0..80 {
            let max_mag = match trial % 5 {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                _ => 63,
            };
            let ch_i8: Vec<i8> = (0..n).map(|_| rng.next_i8(max_mag)).collect();
            let ch_i16: Vec<i16> = ch_i8.iter().map(|&v| i16::from(v)).collect();
            let ch_f32: Vec<f32> = ch_i8.iter().map(|&v| f32::from(v) * 0.5).collect();

            let rc = sc_c.decode_into(&ch_i8, &mut ws_sc_c, &mut uc).unwrap();
            let rf = sc_f.decode_into(&ch_i8, &mut ws_sc_f, &mut uf).unwrap();
            assert_eq!(uc, uf, "SC i8 {name} trial {trial} u mismatch");
            assert_eq!(rc, rf, "SC i8 {name} trial {trial} report mismatch");

            if n <= 8 {
                let ls = [1usize, 2, 3, 4, 8];
                verify_sc_and_scl_i8(spec, &tree, &ch_i8, &ls);
                verify_sc_and_scl_i16(spec, &tree, &ch_i16, &ls);
                verify_sc_and_scl_f32(spec, &tree, &ch_f32, Rule::MinSum, &ls, true);
            }

            if trial < 30 {
                for &l in &[1usize, 2, 3, 4, 8, 16] {
                    let scl_c =
                        SclDecoder::new(&tree, l, Rule::MinSum, Traversal::Canonical).unwrap();
                    let scl_f = SclDecoder::new(&tree, l, Rule::MinSum, Traversal::Fast).unwrap();
                    let mut ws_c = scl_c.workspace::<i8>().unwrap();
                    let mut ws_f = scl_f.workspace::<i8>().unwrap();
                    let r_c = scl_c.decode_into(&ch_i8, &mut ws_c, &mut uc).unwrap();
                    let r_f = scl_f.decode_into(&ch_i8, &mut ws_f, &mut uf).unwrap();
                    assert_eq!(
                        r_c, r_f,
                        "SCL i8 {name} L={l} trial {trial} report mismatch"
                    );
                    assert_eq!(uc, uf, "SCL i8 {name} L={l} trial {trial} u mismatch");
                    for (cc, cf) in ws_c.candidates().zip(ws_f.candidates()) {
                        assert_eq!(
                            cc.u_hat, cf.u_hat,
                            "SCL cand u mismatch {name} L={l} trial {trial}"
                        );
                        assert_eq!(
                            cc.path_metric, cf.path_metric,
                            "SCL cand pm mismatch {name} L={l} trial {trial}"
                        );
                    }

                    // Also exercise i16 internal path (i8) vs i32 path (i16 input).
                    let mut ws_i16_c = scl_c.workspace::<i16>().unwrap();
                    let mut ws_i16_f = scl_f.workspace::<i16>().unwrap();
                    let mut u16c = vec![0u8; n];
                    let mut u16f = vec![0u8; n];
                    let r16c = scl_c
                        .decode_into(&ch_i16, &mut ws_i16_c, &mut u16c)
                        .unwrap();
                    let r16f = scl_f
                        .decode_into(&ch_i16, &mut ws_i16_f, &mut u16f)
                        .unwrap();
                    assert_eq!(r16c, r16f);
                    assert_eq!(u16c, u16f);
                    assert_eq!(uc, u16c, "i8(i16 internal) must match i16(i32 internal)");

                    let mut ws_fc = scl_c.workspace::<f32>().unwrap();
                    let mut ws_ff = scl_f.workspace::<f32>().unwrap();
                    let rfc = scl_c.decode_into(&ch_f32, &mut ws_fc, &mut uc).unwrap();
                    let rff = scl_f.decode_into(&ch_f32, &mut ws_ff, &mut uf).unwrap();
                    assert_eq!(
                        rfc, rff,
                        "SCL f32 {name} L={l} trial {trial} report mismatch"
                    );
                    assert_eq!(uc, uf, "SCL f32 {name} L={l} trial {trial} u mismatch");
                }
            }
        }
    }
}

#[test]
fn heavy_tie_rate1_spc_m16_and_m32_match_canonical() {
    // Targets `resolve_ties_small` (`c_pm == discard_floor` and `c_pm == b_bound`) and `r <= 9`.
    let spec_r1_16 = vec![FrozenSpec::Free; 16];
    let mut spec_spc_16 = vec![FrozenSpec::Free; 16];
    spec_spc_16[0] = FrozenSpec::FrozenZero;
    let mut spec_spc_odd_16 = vec![FrozenSpec::Free; 16];
    spec_spc_odd_16[0] = FrozenSpec::FrozenOne;
    let mut spec_r1_32 = vec![FrozenSpec::Free; 32];
    spec_r1_32[0] = FrozenSpec::FrozenZero;

    let mut rng = SplitMix64(0x1357_2468_ace0_bdf9);
    for (label, spec) in [
        ("r1_16", spec_r1_16),
        ("spc0_16", spec_spc_16),
        ("spc1_16", spec_spc_odd_16),
        ("spc0_32", spec_r1_32),
    ] {
        let tree = PolarTree::new(&spec).unwrap();
        let n = tree.len();
        for &l in &[2usize, 4, 8, 12, 16] {
            let dec_c = SclDecoder::new(&tree, l, Rule::MinSum, Traversal::Canonical).unwrap();
            let dec_f = SclDecoder::new(&tree, l, Rule::MinSum, Traversal::Fast).unwrap();
            let mut ws_c = dec_c.workspace::<i8>().unwrap();
            let mut ws_f = dec_f.workspace::<i8>().unwrap();
            let mut uc = vec![0u8; n];
            let mut uf = vec![0u8; n];

            // Structured boundary-tie vectors + small-alphabet random frames.
            let mut cases: Vec<Vec<i8>> = vec![
                vec![0i8; n],
                vec![1i8; n],
                vec![-1i8; n],
                (0..n).map(|i| if i < 4 { 0 } else { 2 }).collect(),
                (0..n)
                    .map(|i| {
                        if i < 3 {
                            1
                        } else if i < 10 {
                            2
                        } else {
                            5
                        }
                    })
                    .collect(),
                (0..n).map(|i| if i % 2 == 0 { 1 } else { -1 }).collect(),
            ];
            for trial in 0..50 {
                let mag = match trial % 4 {
                    0 => 1,
                    1 => 2,
                    2 => 3,
                    _ => 5,
                };
                cases.push((0..n).map(|_| rng.next_i8(mag)).collect());
            }

            for (ci, ch) in cases.iter().enumerate() {
                let rc = dec_c.decode_into(ch, &mut ws_c, &mut uc).unwrap();
                let rf = dec_f.decode_into(ch, &mut ws_f, &mut uf).unwrap();
                assert_eq!(rc, rf, "{label} L={l} case={ci} report mismatch");
                assert_eq!(uc, uf, "{label} L={l} case={ci} u mismatch");
                for (cc, cf) in ws_c.candidates().zip(ws_f.candidates()) {
                    assert_eq!(
                        cc.u_hat, cf.u_hat,
                        "{label} L={l} case={ci} cand u mismatch"
                    );
                    assert_eq!(
                        cc.path_metric, cf.path_metric,
                        "{label} L={l} case={ci} cand pm mismatch"
                    );
                }
            }
        }
    }
}

#[test]
fn sc_soa_batch_matches_single_frame_including_ties_and_sentinels() {
    let mut rng = SplitMix64(0xdead_beef_cafe_1234);
    for &n in &[16usize, 64, 256, 512] {
        let mut spec = vec![FrozenSpec::Free; n];
        for (i, s) in spec.iter_mut().enumerate() {
            if i % 3 == 0 || i < n / 8 {
                *s = if i % 5 == 0 {
                    FrozenSpec::FrozenOne
                } else {
                    FrozenSpec::FrozenZero
                };
            }
        }
        let tree = PolarTree::new(&spec).unwrap();
        let frames = 37usize; // spans full 32/16/8-wide SoA chunks + partial tail

        for &traversal in &[Traversal::Fast, Traversal::Canonical] {
            let dec = ScDecoder::new(&tree, Rule::MinSum, traversal).unwrap();
            let mut ws_single = dec.workspace::<i8>().unwrap();
            let mut ws_batch: Vec<_> = (0..frames)
                .map(|_| dec.workspace::<i8>().unwrap())
                .collect();

            let mut ch_i8 = Vec::with_capacity(frames * n);
            for f in 0..frames {
                for _ in 0..n {
                    let v = match f {
                        0 => 0i8, // all zeros (tie fallback)
                        5 => {
                            if rng.next_u64() & 1 == 0 {
                                1
                            } else {
                                -1
                            }
                        } // heavy ties
                        19 => i8::MIN, // sentinel clamped to -63 or -inf
                        _ => rng.next_i8(15),
                    };
                    ch_i8.push(v);
                }
            }
            // Inject an actual i8::MAX / -127 sentinel check via f32 batch below, plus confirm
            // i8::MIN (which is -63 in softmetric!) or full i8 batch matches single frame exactly.
            let mut out_batch = vec![0xAAu8; frames * n];
            let mut res_batch = vec![Err(Error::UnsupportedRule); frames];
            sc_decode_batch_into(&dec, &ch_i8, &mut ws_batch, &mut out_batch, &mut res_batch);

            let mut out_single = vec![0xAAu8; n];
            for f in 0..frames {
                let res_s =
                    dec.decode_into(&ch_i8[f * n..(f + 1) * n], &mut ws_single, &mut out_single);
                assert_eq!(
                    res_batch[f], res_s,
                    "sc_soa i8 n={n} trav={traversal:?} f={f}"
                );
                if res_s.is_ok() {
                    assert_eq!(&out_batch[f * n..(f + 1) * n], out_single.as_slice());
                } else {
                    assert_eq!(&out_batch[f * n..(f + 1) * n], vec![0xAAu8; n].as_slice());
                }
            }

            #[cfg(feature = "parallel")]
            {
                let mut out_par = vec![0xAAu8; frames * n];
                let mut res_par = vec![Err(Error::UnsupportedRule); frames];
                sc_decode_batch_par_into(&dec, &ch_i8, &mut ws_batch, &mut out_par, &mut res_par);
                assert_eq!(res_par, res_batch);
                assert_eq!(out_par, out_batch);
            }

            // f32 SoA batch including a frame with +/- infinity sentinel.
            let mut ws_f_single = dec.workspace::<f32>().unwrap();
            let mut ws_f_batch: Vec<_> = (0..frames)
                .map(|_| dec.workspace::<f32>().unwrap())
                .collect();
            let mut ch_f32: Vec<f32> = ch_i8.iter().map(|&v| f32::from(v) * 0.25).collect();
            // Frame 17 violates a FrozenZero bit with -inf -> triggers EmptySupport inside chunk!
            ch_f32[17 * n..17 * n + n].fill(f32::NEG_INFINITY);

            let mut out_f_batch = vec![0x55u8; frames * n];
            let mut res_f_batch = vec![Err(Error::UnsupportedRule); frames];
            sc_decode_batch_into(
                &dec,
                &ch_f32,
                &mut ws_f_batch,
                &mut out_f_batch,
                &mut res_f_batch,
            );

            let mut out_f_single = vec![0x55u8; n];
            for f in 0..frames {
                out_f_single.fill(0x55);
                let res_s = dec.decode_into(
                    &ch_f32[f * n..(f + 1) * n],
                    &mut ws_f_single,
                    &mut out_f_single,
                );
                assert_eq!(
                    res_f_batch[f], res_s,
                    "sc_soa f32 n={n} trav={traversal:?} f={f}"
                );
                assert_eq!(&out_f_batch[f * n..(f + 1) * n], out_f_single.as_slice());
            }
        }
    }
}

#[test]
fn sc_soa_polar_constituents_and_sentinels_match_single_frame() {
    // Exercises SoA Rate0 (all-zero & mixed), Rep (c1<c0 & c0<=c1), Rate1, Spc (even/odd, clean & tie),
    // zero_left fused Rate0+g_zero, Type1..5 recursion, i8/f32 sentinels, and parallel chunking.
    let mut rng = SplitMix64(0x9876_5432_10fe_dcba);
    for &n in &[32usize, 64, 256, 512] {
        // Build two realistic polar masks:
        // (a) pure zero-frozen mask producing Rate0(zero), Rep, Spc(even), Rate1, Type1..5
        // (b) mixed mask with an odd-parity Spc (FrozenOne) and non-zero Rate0
        let mut spec_zero = vec![FrozenSpec::Free; n];
        for (i, s) in spec_zero.iter_mut().enumerate() {
            if i < n / 4 || (i >= n / 2 && i < n / 2 + n / 8) {
                *s = FrozenSpec::FrozenZero;
            }
        }
        // Carve out a clean Rep(8) and Spc(8) at [n/4..n/4+16] and Rate1(>=16) at end.
        spec_zero[n / 4..n / 4 + 7].fill(FrozenSpec::FrozenZero);
        spec_zero[n / 4 + 7] = FrozenSpec::Free;
        spec_zero[n / 4 + 8] = FrozenSpec::FrozenZero;
        spec_zero[n / 4 + 9..n / 4 + 16].fill(FrozenSpec::Free);

        let mut spec_odd = spec_zero.clone();
        spec_odd[n / 4 + 8] = FrozenSpec::FrozenOne;
        spec_odd[0] = FrozenSpec::FrozenOne;

        let frames = 34usize; // full 32-lane V4 / 16-lane V3 / 8-lane V3 chunks + tail
        for (tag, spec) in [("zero", spec_zero), ("odd", spec_odd)] {
            let tree = PolarTree::new(&spec).unwrap();
            for &traversal in &[Traversal::Fast, Traversal::Canonical] {
                let dec = ScDecoder::new(&tree, Rule::MinSum, traversal).unwrap();
                let mut ws_single = dec.workspace::<i8>().unwrap();
                let mut ws_batch: Vec<_> = (0..frames)
                    .map(|_| dec.workspace::<i8>().unwrap())
                    .collect();

                // Clean finite frames (all 32/16/8 lanes stay on SoA fast path including Spc & Rate1!).
                let mut ch_i8 = Vec::with_capacity(frames * n);
                for f in 0..frames {
                    for i in 0..n {
                        let base = match f % 4 {
                            0 => 1 + (rng.next_u64() % 11) as i8,
                            1 => -(1 + (rng.next_u64() % 11) as i8),
                            2 => {
                                let m = 1 + ((rng.next_u64() % 15) as i8);
                                if ((i + f) & 1) == 0 { m } else { -m }
                            }
                            _ => {
                                let v = rng.next_i8(12);
                                if v == 0 { 1 } else { v }
                            }
                        };
                        ch_i8.push(base);
                    }
                }
                let mut out_batch = vec![0xAAu8; frames * n];
                let mut res_batch = vec![Err(Error::UnsupportedRule); frames];
                sc_decode_batch_into(&dec, &ch_i8, &mut ws_batch, &mut out_batch, &mut res_batch);

                let mut out_single = vec![0xAAu8; n];
                for f in 0..frames {
                    let res_s = dec.decode_into(
                        &ch_i8[f * n..(f + 1) * n],
                        &mut ws_single,
                        &mut out_single,
                    );
                    assert_eq!(res_batch[f], res_s, "i8 {tag} n={n} {traversal:?} f={f}");
                    assert_eq!(&out_batch[f * n..(f + 1) * n], out_single.as_slice());
                }

                // Now test i8 sentinel (`127` / `-127`) fallback without mutating failed frame.
                let mut ch_sent = ch_i8.clone();
                ch_sent[3] = 127;
                sc_decode_batch_into(
                    &dec,
                    &ch_sent,
                    &mut ws_batch,
                    &mut out_batch,
                    &mut res_batch,
                );
                for f in 0..frames {
                    let res_s = dec.decode_into(
                        &ch_sent[f * n..(f + 1) * n],
                        &mut ws_single,
                        &mut out_single,
                    );
                    assert_eq!(res_batch[f], res_s, "i8 sent {tag} n={n} f={f}");
                    if res_s.is_ok() {
                        assert_eq!(&out_batch[f * n..(f + 1) * n], out_single.as_slice());
                    }
                }

                // Clean finite f32 SoA batch covering Spc, Rate1, Rep, Rate0, and zero_left.
                let mut ws_f_single = dec.workspace::<f32>().unwrap();
                let mut ws_f_batch: Vec<_> = (0..frames)
                    .map(|_| dec.workspace::<f32>().unwrap())
                    .collect();
                let ch_f32: Vec<f32> = ch_i8.iter().map(|&v| f32::from(v) * 0.25).collect();
                let mut out_f_batch = vec![0x55u8; frames * n];
                let mut res_f_batch = vec![Err(Error::UnsupportedRule); frames];
                sc_decode_batch_into(
                    &dec,
                    &ch_f32,
                    &mut ws_f_batch,
                    &mut out_f_batch,
                    &mut res_f_batch,
                );

                let mut out_f_single = vec![0x55u8; n];
                for f in 0..frames {
                    let res_s = dec.decode_into(
                        &ch_f32[f * n..(f + 1) * n],
                        &mut ws_f_single,
                        &mut out_f_single,
                    );
                    assert_eq!(res_f_batch[f], res_s, "f32 {tag} n={n} {traversal:?} f={f}");
                    assert_eq!(&out_f_batch[f * n..(f + 1) * n], out_f_single.as_slice());
                }

                #[cfg(feature = "parallel")]
                {
                    let mut out_par = vec![0x55u8; frames * n];
                    let mut res_par = vec![Err(Error::UnsupportedRule); frames];
                    sc_decode_batch_par_into(
                        &dec,
                        &ch_f32,
                        &mut ws_f_batch,
                        &mut out_par,
                        &mut res_par,
                    );
                    assert_eq!(res_par, res_f_batch);
                    assert_eq!(out_par, out_f_batch);
                }
            }
        }
    }
}
