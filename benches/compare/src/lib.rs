//! Standalone permissive-competitor comparison harness and verification
//! gate for `sc-engine` against `syndrome`, `polar_codec`, `comnum-fec`, and
//! pinned MIT AFF3CT v4.8.0 (`Decoder_polar_SC_fast_sys` / `Decoder_polar_SCL_fast_sys`).

#![deny(unsafe_code)]

#[allow(unsafe_code)]
pub mod aff3ct {
    use core::ffi::c_void;

    unsafe extern "C" {
        fn sc_engine_aff3ct_mipp_lanes_f32() -> i32;
        fn sc_engine_aff3ct_sc_new(k: i32, n: i32, frozen_ptr: *const u8) -> *mut c_void;
        fn sc_engine_aff3ct_sc_free(handle: *mut c_void);
        fn sc_engine_aff3ct_sc_decode_cw(
            handle: *mut c_void,
            llrs: *const f32,
            out_x: *mut u8,
            n: usize,
        );
        fn sc_engine_aff3ct_scl_new(k: i32, n: i32, l: i32, frozen_ptr: *const u8) -> *mut c_void;
        fn sc_engine_aff3ct_scl_free(handle: *mut c_void);
        fn sc_engine_aff3ct_scl_decode_cw(
            handle: *mut c_void,
            llrs: *const f32,
            out_x: *mut u8,
            n: usize,
        );
    }

    pub fn mipp_lanes_f32() -> i32 {
        // SINCE `sc_engine_aff3ct_mipp_lanes_f32` returns a compile-time constant integer,
        // THUS calling it has no memory or aliasing preconditions.
        unsafe { sc_engine_aff3ct_mipp_lanes_f32() }
    }

    pub struct Aff3ctSc {
        handle: *mut c_void,
        n: usize,
    }

    impl Aff3ctSc {
        pub fn new(k: usize, n: usize, is_frozen: &[bool]) -> Self {
            assert_eq!(is_frozen.len(), n);
            let frozen: Vec<u8> = is_frozen.iter().map(|&f| u8::from(f)).collect();
            let k_i32 = i32::try_from(k).expect("k fits i32");
            let n_i32 = i32::try_from(n).expect("n fits i32");
            // SINCE `frozen` has length `n` and lives for the duration of the constructor call,
            // THUS reading `n` bytes from `frozen.as_ptr()` is valid and in bounds.
            let handle = unsafe { sc_engine_aff3ct_sc_new(k_i32, n_i32, frozen.as_ptr()) };
            assert!(!handle.is_null(), "AFF3CT SC constructor failed");
            Self { handle, n }
        }

        pub fn decode_cw(&mut self, llrs: &[f32], out_x: &mut [u8]) {
            assert_eq!(llrs.len(), self.n);
            assert_eq!(out_x.len(), self.n);
            // SINCE `self.handle` is a valid uniquely owned `ScWrapper` and both slices
            // have length `self.n` with non-overlapping borrows,
            // THUS the C++ decode call reads and writes strictly in bounds.
            unsafe {
                sc_engine_aff3ct_sc_decode_cw(self.handle, llrs.as_ptr(), out_x.as_mut_ptr(), self.n)
            };
        }
    }

    impl Drop for Aff3ctSc {
        fn drop(&mut self) {
            // SINCE `self.handle` was allocated by `sc_engine_aff3ct_sc_new` and is freed once,
            // THUS deleting it in `Drop` is sound.
            unsafe { sc_engine_aff3ct_sc_free(self.handle) };
        }
    }

    pub struct Aff3ctScl {
        handle: *mut c_void,
        n: usize,
    }

    impl Aff3ctScl {
        pub fn new(k: usize, n: usize, list_size: usize, is_frozen: &[bool]) -> Self {
            assert_eq!(is_frozen.len(), n);
            let frozen: Vec<u8> = is_frozen.iter().map(|&f| u8::from(f)).collect();
            let k_i32 = i32::try_from(k).expect("k fits i32");
            let n_i32 = i32::try_from(n).expect("n fits i32");
            let l_i32 = i32::try_from(list_size).expect("list_size fits i32");
            // SINCE `frozen` has length `n` and lives for the duration of the constructor call,
            // THUS reading `n` bytes from `frozen.as_ptr()` is valid and in bounds.
            let handle = unsafe { sc_engine_aff3ct_scl_new(k_i32, n_i32, l_i32, frozen.as_ptr()) };
            assert!(!handle.is_null(), "AFF3CT SCL constructor failed");
            Self { handle, n }
        }

        pub fn decode_cw(&mut self, llrs: &[f32], out_x: &mut [u8]) {
            assert_eq!(llrs.len(), self.n);
            assert_eq!(out_x.len(), self.n);
            // SINCE `self.handle` is a valid uniquely owned `SclWrapper` and both slices
            // have length `self.n` with non-overlapping borrows,
            // THUS the C++ decode call reads and writes strictly in bounds.
            unsafe {
                sc_engine_aff3ct_scl_decode_cw(
                    self.handle,
                    llrs.as_ptr(),
                    out_x.as_mut_ptr(),
                    self.n,
                )
            };
        }
    }

    impl Drop for Aff3ctScl {
        fn drop(&mut self) {
            // SINCE `self.handle` was allocated by `sc_engine_aff3ct_scl_new` and is freed once,
            // THUS deleting it in `Drop` is sound.
            unsafe { sc_engine_aff3ct_scl_free(self.handle) };
        }
    }
}

use comnum_fec::polar::PolarCode;
use polar_codec::{DecoderPolar, EncoderPolar};
use sc_engine::sc::{self, ScDecoder};
use sc_engine::scl::{self, SclDecoder};
use sc_engine::tree::{FrozenSpec, PolarTree, polar_transform_in_place};
use sc_engine::{Error, Rule, Traversal};
use softmetric::channel::awgn_llr_into;
use softmetric::quantize::UniformQuantizer;
use syndrome::polar::{PolarDecoder, PolarEncoder};
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{Domain, FrameAddress, Seed};

pub const FRAME_COUNT: usize = 4;
pub const BATCH_FRAMES: usize = 64;
pub const BIAWGN_SIGMA: f32 = 0.50;

#[derive(Clone)]
pub enum OwnedSpec {
    Free,
    FrozenZero,
    Affine { constant: bool, deps: Vec<usize> },
}

pub struct PolarGeometry {
    pub n: usize,
    pub k: usize,
    pub is_frozen: Vec<bool>,
    pub probed_positions: Vec<usize>,
    pub sorted_info_positions: Vec<usize>,
    pub static_specs: Vec<OwnedSpec>,
    pub dynamic_specs: Vec<OwnedSpec>,
}

pub struct FrameData {
    pub msg_syn: Vec<u8>,
    pub msg_sorted: Vec<u8>,
    pub sys_bits: Vec<u8>,
    pub u_true: Vec<u8>,
    pub x_true: Vec<u8>,
    pub f32_llrs: Vec<f32>,
    pub f64_llrs: Vec<f64>,
    pub i8_llrs: Vec<i8>,
}

pub struct PolarBundle {
    pub geom: PolarGeometry,
    pub static_tree: PolarTree,
    pub dynamic_tree: PolarTree,
    pub static_frames: Vec<FrameData>,
    pub dynamic_frames: Vec<FrameData>,
}

#[derive(Debug)]
pub struct VerificationReport {
    pub geometries_verified: usize,
    pub frames_per_geometry: usize,
    pub batch_frames_verified: usize,
}

fn compile_tree(specs: &[OwnedSpec]) -> PolarTree {
    let borrowed: Vec<FrozenSpec<'_>> = specs
        .iter()
        .map(|entry| match entry {
            OwnedSpec::Free => FrozenSpec::Free,
            OwnedSpec::FrozenZero => FrozenSpec::FrozenZero,
            OwnedSpec::Affine { constant, deps } => FrozenSpec::Affine {
                constant: *constant,
                dependencies: deps.as_slice(),
            },
        })
        .collect();
    PolarTree::new(&borrowed).unwrap()
}

/// Probe `syndrome::polar::PolarEncoder` basis vectors to extract the exact
/// natural-order frozen mask and info-coordinate ordering used by `syndrome`.
pub fn probe_geometry(n: usize, k: usize) -> PolarGeometry {
    let syn_enc = PolarEncoder::new(n, k).unwrap();
    let mut is_frozen = vec![true; n];
    let mut probed_positions = Vec::with_capacity(k);
    let mut basis = vec![0u8; k];
    let mut cw = vec![0u8; n];

    for i in 0..k {
        basis.fill(0);
        basis[i] = 1;
        syn_enc.encode(&basis, &mut cw).unwrap();
        polar_transform_in_place(&mut cw);

        let mut ones = cw
            .iter()
            .enumerate()
            .filter_map(|(pos, &bit)| (bit == 1).then_some(pos));
        let pos = ones
            .next()
            .expect("syndrome basis vector must produce a non-zero transform input");
        assert!(
            ones.next().is_none(),
            "syndrome basis vector e_{i} did not map to a single transform coordinate"
        );
        assert!(
            is_frozen[pos],
            "duplicate coordinate {pos} in syndrome basis probe"
        );
        is_frozen[pos] = false;
        probed_positions.push(pos);
    }

    let sorted_info_positions: Vec<usize> = (0..n).filter(|&i| !is_frozen[i]).collect();
    assert_eq!(sorted_info_positions.len(), k);

    let static_specs: Vec<OwnedSpec> = is_frozen
        .iter()
        .map(|&frozen| {
            if frozen {
                OwnedSpec::FrozenZero
            } else {
                OwnedSpec::Free
            }
        })
        .collect();

    let mut dynamic_specs = static_specs.clone();
    // Place causal PC-Polar affine checks across distinct 64-byte `u` chunks.
    for (parity_idx, &anchor) in [n / 4, n / 2, (3 * n) / 4].iter().enumerate() {
        let Some(target) = (anchor..n).find(|&pos| is_frozen[pos]) else {
            continue;
        };
        let earlier_free: Vec<usize> = (0..target).filter(|&pos| !is_frozen[pos]).collect();
        if earlier_free.is_empty() {
            continue;
        }
        let mut deps = Vec::new();
        let mut seen_chunk = usize::MAX;
        for &pos in &earlier_free {
            let chunk = pos / 64;
            if chunk != seen_chunk {
                deps.push(pos);
                seen_chunk = chunk;
            }
        }
        if deps.len() == 1 && earlier_free.len() > 1 {
            deps.push(earlier_free[earlier_free.len() - 1]);
        }
        if deps.len() > 4 {
            let step = (deps.len() / 4).max(1);
            deps = deps.iter().copied().step_by(step).take(4).collect();
        }
        deps.sort_unstable();
        deps.dedup();
        dynamic_specs[target] = OwnedSpec::Affine {
            constant: !parity_idx.is_multiple_of(2),
            deps,
        };
    }

    PolarGeometry {
        n,
        k,
        is_frozen,
        probed_positions,
        sorted_info_positions,
        static_specs,
        dynamic_specs,
    }
}

fn deterministic_bits_u8(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Seed::new(seed).stream(0).rng(Domain::BitFlip);
    (0..len).map(|_| (rng.next_u64() & 1) as u8).collect()
}

fn build_frame(
    geom: &PolarGeometry,
    specs: &[OwnedSpec],
    msg_seed: u64,
    noise_master: Seed,
    noise_frame_start: &mut u64,
) -> FrameData {
    let n = geom.n;
    let k = geom.k;
    let msg_syn = deterministic_bits_u8(k, msg_seed);
    let mut u_true = vec![0u8; n];
    for (&pos, &bit) in geom.probed_positions.iter().zip(&msg_syn) {
        u_true[pos] = bit;
    }
    for (i, entry) in specs.iter().enumerate() {
        if let OwnedSpec::Affine { constant, deps } = entry {
            let mut acc = u8::from(*constant);
            for &dep in deps {
                acc ^= u_true[dep];
            }
            u_true[i] = acc;
        }
    }

    let mut x_true = u_true.clone();
    polar_transform_in_place(&mut x_true);

    let msg_sorted: Vec<u8> = geom
        .sorted_info_positions
        .iter()
        .map(|&p| u_true[p])
        .collect();
    let sys_bits: Vec<u8> = geom
        .sorted_info_positions
        .iter()
        .map(|&p| x_true[p])
        .collect();

    let mut f32_llrs = vec![0.0f32; n];
    loop {
        let frame_id = *noise_frame_start;
        *noise_frame_start += 1;
        let mut ch = BiAwgn::new(
            noise_master.frame(FrameAddress {
                link: 0,
                frame: frame_id,
            }),
            BIAWGN_SIGMA,
        )
        .unwrap();
        let received = ch.apply(Bits::unpacked(&x_true)).unwrap();
        awgn_llr_into(&received, ch.variance(), &mut f32_llrs);
        let init_errors = f32_llrs
            .iter()
            .zip(&x_true)
            .filter(|&(&llr, &bit)| u8::from(llr < 0.0) != bit)
            .count();
        if init_errors >= 2 {
            break;
        }
    }
    assert!(f32_llrs.iter().all(|v| v.is_finite()));

    let f64_llrs: Vec<f64> = f32_llrs.iter().map(|&v| f64::from(v)).collect();
    let mut i8_llrs = vec![0i8; n];
    UniformQuantizer::<i8>::default().quantize_into(&f32_llrs, &mut i8_llrs);

    FrameData {
        msg_syn,
        msg_sorted,
        sys_bits,
        u_true,
        x_true,
        f32_llrs,
        f64_llrs,
        i8_llrs,
    }
}

pub fn make_polar_bundle(n: usize, k: usize) -> PolarBundle {
    let geom = probe_geometry(n, k);
    let static_tree = compile_tree(&geom.static_specs);
    let dynamic_tree = compile_tree(&geom.dynamic_specs);
    assert!(dynamic_tree.has_dynamic());

    let noise_master = Seed::new(0x504F_4C41_5200_0000 + n as u64);
    let mut frame_cursor = 0u64;
    let mut static_frames = Vec::with_capacity(FRAME_COUNT);
    let mut dynamic_frames = Vec::with_capacity(FRAME_COUNT);

    for idx in 0..FRAME_COUNT {
        static_frames.push(build_frame(
            &geom,
            &geom.static_specs,
            0x5354_4154_0000 + ((n as u64) << 8) + idx as u64,
            noise_master,
            &mut frame_cursor,
        ));
        dynamic_frames.push(build_frame(
            &geom,
            &geom.dynamic_specs,
            0x4459_4E41_0000 + ((n as u64) << 8) + idx as u64,
            noise_master,
            &mut frame_cursor,
        ));
    }

    PolarBundle {
        geom,
        static_tree,
        dynamic_tree,
        static_frames,
        dynamic_frames,
    }
}

/// Verify end-to-end codeword and decoded-message agreement across `sc-engine`
/// (`SC`, `Fast-SSC`, `SCL`, `Fast-SSCL`, `Exact`, `PC-Polar`, batch) and
/// permissive competitors (`syndrome`, `polar_codec`, `comnum-fec`, AFF3CT v4.8.0).
pub fn verify_all() -> VerificationReport {
    for (n, k) in [(256usize, 128usize), (1024usize, 512usize)] {
        let bundle = make_polar_bundle(n, k);
        let geom = &bundle.geom;
        let st = &bundle.static_tree;
        let dt = &bundle.dynamic_tree;

        // 1. Verify encoder match with `syndrome` and codeword validity in `polar_codec`.
        let syn_enc = PolarEncoder::new(n, k).unwrap();
        let mut pc_enc = EncoderPolar::new(k, n, &geom.is_frozen);
        let mut cw_buf = vec![0u8; n];
        for frame in &bundle.static_frames {
            syn_enc.encode(&frame.msg_syn, &mut cw_buf).unwrap();
            assert_eq!(
                cw_buf, frame.x_true,
                "syndrome PolarEncoder mismatch at ({n}, {k})"
            );
            assert!(
                pc_enc.is_codeword(&frame.x_true),
                "polar_codec EncoderPolar::is_codeword rejected natural codeword at ({n}, {k})"
            );
            pc_enc.set_sys(true);
            pc_enc.encode(&frame.sys_bits, &mut cw_buf);
            assert_eq!(
                cw_buf, frame.x_true,
                "polar_codec systematic re-encode mismatch at ({n}, {k})"
            );
        }

        // 2. Verify SC `f32` & `i8` & `Exact` parity (`sc-engine` vs `syndrome`).
        let sc_fast_f32 = ScDecoder::new(st, Rule::MinSum, Traversal::Fast).unwrap();
        let sc_canon_f32 = ScDecoder::new(st, Rule::MinSum, Traversal::Canonical).unwrap();
        let sc_exact_f32 = ScDecoder::new(st, Rule::Exact, Traversal::Fast).unwrap();
        let sc_fast_i8 = ScDecoder::new(st, Rule::MinSum, Traversal::Fast).unwrap();
        let sc_canon_i8 = ScDecoder::new(st, Rule::MinSum, Traversal::Canonical).unwrap();
        let mut ws_f32 = sc_fast_f32.workspace::<f32>().unwrap();
        let mut ws_exact = sc_exact_f32.workspace::<f32>().unwrap();
        let mut ws_i8_f = sc_fast_i8.workspace::<i8>().unwrap();
        let mut ws_i8_c = sc_canon_i8.workspace::<i8>().unwrap();

        let syn_sc = PolarDecoder::new(n, k, 1, None).unwrap();
        let mut aff3ct_sc = aff3ct::Aff3ctSc::new(k, n, &geom.is_frozen);

        let mut u_out = vec![0u8; n];
        let mut u_out_alt = vec![0u8; n];
        let mut syn_out = vec![0u8; k];
        let mut aff3ct_x = vec![0u8; n];

        for (idx, frame) in bundle.static_frames.iter().enumerate() {
            sc_fast_f32
                .decode_into(&frame.f32_llrs, &mut ws_f32, &mut u_out)
                .unwrap();
            assert_eq!(
                u_out, frame.u_true,
                "sc-engine SC Fast f32 failed ({n},{k}) #{idx}"
            );

            sc_canon_f32
                .decode_into(&frame.f32_llrs, &mut ws_f32, &mut u_out_alt)
                .unwrap();
            assert_eq!(u_out_alt, u_out);

            sc_exact_f32
                .decode_into(&frame.f32_llrs, &mut ws_exact, &mut u_out_alt)
                .unwrap();
            assert_eq!(u_out_alt, frame.u_true);

            sc_fast_i8
                .decode_into(&frame.i8_llrs, &mut ws_i8_f, &mut u_out)
                .unwrap();
            sc_canon_i8
                .decode_into(&frame.i8_llrs, &mut ws_i8_c, &mut u_out_alt)
                .unwrap();
            assert_eq!(
                u_out, u_out_alt,
                "sc-engine SC i8 Fast vs Canonical mismatch"
            );
            assert_eq!(
                u_out, frame.u_true,
                "sc-engine SC i8 failed ({n},{k}) #{idx}"
            );

            syn_sc.decode_sc(&frame.f32_llrs, &mut syn_out).unwrap();
            assert_eq!(
                syn_out, frame.msg_syn,
                "syndrome SC decode mismatch at ({n},{k}) #{idx}"
            );

            aff3ct_sc.decode_cw(&frame.f32_llrs, &mut aff3ct_x);
            assert_eq!(
                aff3ct_x, frame.x_true,
                "AFF3CT SC_fast_sys mismatch at ({n},{k}) #{idx}"
            );
        }

        // 3. Verify SCL (`L = 4`, `L = 8`) parity across `sc-engine`, `syndrome`, `polar_codec`, `comnum-fec`.
        for list_size in [4usize, 8usize] {
            let scl_fast_f32 =
                SclDecoder::new(st, list_size, Rule::MinSum, Traversal::Fast).unwrap();
            let scl_canon_f32 =
                SclDecoder::new(st, list_size, Rule::MinSum, Traversal::Canonical).unwrap();
            let scl_fast_i8 =
                SclDecoder::new(st, list_size, Rule::MinSum, Traversal::Fast).unwrap();
            let scl_canon_i8 =
                SclDecoder::new(st, list_size, Rule::MinSum, Traversal::Canonical).unwrap();
            let mut ws_scl_f32 = scl_fast_f32.workspace::<f32>().unwrap();
            let mut ws_scl_i8_f = scl_fast_i8.workspace::<i8>().unwrap();
            let mut ws_scl_i8_c = scl_canon_i8.workspace::<i8>().unwrap();

            let syn_scl = PolarDecoder::new(n, k, list_size, None).unwrap();
            let mut pc_dec = DecoderPolar::new(k, n, list_size, &geom.is_frozen);
            let comnum_dec = PolarCode::with_positions(n, &geom.sorted_info_positions, &[])
                .unwrap()
                .with_list(list_size)
                .unwrap();
            let mut aff3ct_scl = aff3ct::Aff3ctScl::new(k, n, list_size, &geom.is_frozen);

            let mut pc_out = vec![0u8; k];
            for (idx, frame) in bundle.static_frames.iter().enumerate() {
                scl_fast_f32
                    .decode_into(&frame.f32_llrs, &mut ws_scl_f32, &mut u_out)
                    .unwrap();
                assert_eq!(
                    u_out, frame.u_true,
                    "sc-engine SCL L={list_size} Fast f32 failed ({n},{k}) #{idx}"
                );
                assert_eq!(
                    ws_scl_f32.candidates().next().unwrap().x_hat,
                    frame.x_true.as_slice()
                );

                scl_canon_f32
                    .decode_into(&frame.f32_llrs, &mut ws_scl_f32, &mut u_out_alt)
                    .unwrap();
                assert_eq!(u_out_alt, u_out);

                scl_fast_i8
                    .decode_into(&frame.i8_llrs, &mut ws_scl_i8_f, &mut u_out)
                    .unwrap();
                scl_canon_i8
                    .decode_into(&frame.i8_llrs, &mut ws_scl_i8_c, &mut u_out_alt)
                    .unwrap();
                assert_eq!(
                    u_out, u_out_alt,
                    "sc-engine SCL L={list_size} i8 Fast vs Canonical mismatch"
                );
                assert_eq!(u_out, frame.u_true);

                syn_scl.decode_scl(&frame.f32_llrs, &mut syn_out).unwrap();
                assert_eq!(
                    syn_out, frame.msg_syn,
                    "syndrome SCL L={list_size} mismatch at ({n},{k}) #{idx}"
                );

                let _status = pc_dec.decode(&frame.f32_llrs, &mut pc_out);
                assert_eq!(
                    pc_out, frame.sys_bits,
                    "polar_codec SCL L={list_size} systematic bit mismatch at ({n},{k}) #{idx}"
                );
                pc_enc.set_sys(true);
                pc_enc.encode(&pc_out, &mut cw_buf);
                assert_eq!(
                    cw_buf, frame.x_true,
                    "polar_codec SCL L={list_size} codeword mismatch at ({n},{k}) #{idx}"
                );

                let comnum_paths = comnum_dec.decode_list(&frame.f64_llrs).unwrap();
                assert!(
                    !comnum_paths.is_empty() && comnum_paths[0] == frame.msg_sorted,
                    "comnum-fec SCL L={list_size} mismatch at ({n},{k}) #{idx}"
                );

                aff3ct_scl.decode_cw(&frame.f32_llrs, &mut aff3ct_x);
                assert_eq!(
                    aff3ct_x, frame.x_true,
                    "AFF3CT SCL_fast_sys L={list_size} mismatch at ({n},{k}) #{idx}"
                );
            }

            // 4. Verify dynamic affine PC-Polar self-baselines (`Fast` == `Canonical` for `i8`, matches `u_true`).
            let dyn_fast = SclDecoder::new(dt, list_size, Rule::MinSum, Traversal::Fast).unwrap();
            let dyn_canon =
                SclDecoder::new(dt, list_size, Rule::MinSum, Traversal::Canonical).unwrap();
            let mut ws_dyn_f = dyn_fast.workspace::<i8>().unwrap();
            let mut ws_dyn_c = dyn_canon.workspace::<i8>().unwrap();
            let mut ws_dyn_f32 = dyn_fast.workspace::<f32>().unwrap();
            for (idx, frame) in bundle.dynamic_frames.iter().enumerate() {
                dyn_fast
                    .decode_into(&frame.i8_llrs, &mut ws_dyn_f, &mut u_out)
                    .unwrap();
                dyn_canon
                    .decode_into(&frame.i8_llrs, &mut ws_dyn_c, &mut u_out_alt)
                    .unwrap();
                assert_eq!(
                    u_out, u_out_alt,
                    "dynamic PC-Polar i8 Fast vs Canonical mismatch L={list_size} ({n},{k}) #{idx}"
                );
                assert_eq!(u_out, frame.u_true);

                dyn_fast
                    .decode_into(&frame.f32_llrs, &mut ws_dyn_f32, &mut u_out)
                    .unwrap();
                assert_eq!(u_out, frame.u_true);
            }
        }
    }

    // 5. Verify 64-frame serial vs parallel batch equivalence at (256, 128).
    let bundle256 = make_polar_bundle(256, 128);
    let mut batch_i8 = Vec::with_capacity(BATCH_FRAMES * 256);
    let mut expected_u = Vec::with_capacity(BATCH_FRAMES * 256);
    for idx in 0..BATCH_FRAMES {
        let f = &bundle256.static_frames[idx % FRAME_COUNT];
        batch_i8.extend_from_slice(&f.i8_llrs);
        expected_u.extend_from_slice(&f.u_true);
    }

    let sc_dec = ScDecoder::new(&bundle256.static_tree, Rule::MinSum, Traversal::Fast).unwrap();
    let mut sc_ws: Vec<_> = (0..BATCH_FRAMES)
        .map(|_| sc_dec.workspace::<i8>().unwrap())
        .collect();
    let mut out_seq = vec![0u8; BATCH_FRAMES * 256];
    let mut out_par = vec![0u8; BATCH_FRAMES * 256];
    let mut res_seq = vec![Err(Error::UnsupportedRule); BATCH_FRAMES];
    let mut res_par = vec![Err(Error::UnsupportedRule); BATCH_FRAMES];

    sc::decode_batch_into(&sc_dec, &batch_i8, &mut sc_ws, &mut out_seq, &mut res_seq);
    sc::decode_batch_par_into(&sc_dec, &batch_i8, &mut sc_ws, &mut out_par, &mut res_par);
    assert!(res_seq.iter().all(Result::is_ok));
    assert_eq!(out_seq, expected_u);
    assert_eq!(out_par, expected_u);
    assert_eq!(res_seq, res_par);

    let scl_dec =
        SclDecoder::new(&bundle256.static_tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_ws = scl_dec.workspace::<i8>().unwrap();
    scl::decode_batch_into(&scl_dec, &batch_i8, &mut scl_ws, &mut out_seq, &mut res_seq);
    scl::decode_batch_par_into(&scl_dec, &batch_i8, &mut out_par, &mut res_par).unwrap();
    assert!(res_seq.iter().all(Result::is_ok));
    assert_eq!(out_seq, expected_u);
    assert_eq!(out_par, expected_u);
    assert_eq!(res_seq, res_par);

    VerificationReport {
        geometries_verified: 2,
        frames_per_geometry: FRAME_COUNT,
        batch_frames_verified: BATCH_FRAMES,
    }
}

#[cfg(test)]
mod tests {
    use super::verify_all;

    #[test]
    fn competitor_parity_gate_passes() {
        let rep = verify_all();
        assert_eq!(rep.geometries_verified, 2);
        assert_eq!(rep.frames_per_geometry, 4);
        assert_eq!(rep.batch_frames_verified, 64);
    }
}
