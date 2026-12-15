#[cfg(feature = "parallel")]
use sc_engine::sc::decode_batch_par_into as sc_decode_batch_par_into;
use sc_engine::sc::{ScDecoder, decode_batch_into as sc_decode_batch_into};
#[cfg(feature = "parallel")]
use sc_engine::scl::decode_batch_par_into as scl_decode_batch_par_into;
use sc_engine::scl::{SclDecoder, decode_batch_into as scl_decode_batch_into};
use sc_engine::tree::{FrozenSpec, PolarTree};
use sc_engine::{DecodeReport, Error, Rule, Traversal};
use softmetric::llr::Llr;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ZERO_ALLOC_LOCK: Mutex<()> = Mutex::new(());

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: The caller upholds `GlobalAlloc::alloc` preconditions (nonzero `layout.size()`
        //   and valid power-of-two `layout.align()`), and `System` is a thread-safe allocator.
        // THUS: Delegating `layout` to `System.alloc` satisfies `GlobalAlloc::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: The caller guarantees `ptr` was allocated by `System` with the exact `layout`.
        //
        // ALIASING
        // SINCE: `GlobalAlloc::dealloc` grants exclusive ownership with no live aliases.
        // THUS: Forwarding `(ptr, layout)` to `System.dealloc` is sound.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: The caller upholds `GlobalAlloc::alloc_zeroed` preconditions (nonzero
        //   `layout.size()` and valid alignment), and `System` is thread-safe.
        // THUS: Delegating `layout` to `System.alloc_zeroed` satisfies its contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: The caller guarantees `ptr` was allocated by `System` with `layout`,
        //   `new_size > 0`, and the rounded size does not overflow `isize::MAX`.
        //
        // ALIASING
        // SINCE: `GlobalAlloc::realloc` transfers exclusive ownership of `ptr`.
        // THUS: Forwarding `(ptr, layout, new_size)` to `System.realloc` is sound.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct TrackGuard;

impl TrackGuard {
    fn start() -> Self {
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        TRACK_ALLOCS.with(|c| c.set(true));
        Self
    }

    fn count(&self) -> usize {
        ALLOC_COUNT.load(Ordering::SeqCst)
    }
}

impl Drop for TrackGuard {
    fn drop(&mut self) {
        TRACK_ALLOCS.with(|c| c.set(false));
    }
}

fn make_static_tree(n: usize) -> PolarTree {
    let mut spec = vec![FrozenSpec::Free; n];
    for (i, slot) in spec.iter_mut().enumerate().take(n / 4) {
        *slot = if i % 3 == 0 {
            FrozenSpec::FrozenOne
        } else {
            FrozenSpec::FrozenZero
        };
    }
    for slot in spec.iter_mut().take(n / 2 - 1).skip(n / 4) {
        *slot = FrozenSpec::FrozenZero;
    }
    spec[n / 2] = FrozenSpec::FrozenZero;
    PolarTree::new(&spec).unwrap()
}

fn make_dynamic_tree_128() -> PolarTree {
    let mut spec = vec![FrozenSpec::Free; 128];
    for (i, slot) in spec.iter_mut().enumerate().take(16) {
        *slot = if i % 4 == 0 {
            FrozenSpec::FrozenOne
        } else {
            FrozenSpec::FrozenZero
        };
    }
    for slot in spec.iter_mut().take(31).skip(16) {
        *slot = FrozenSpec::FrozenZero;
    }
    spec[32] = FrozenSpec::FrozenZero;
    let deps_64 = [2usize, 18, 31, 35, 50, 63];
    let deps_96 = [15usize, 32, 64, 80, 95];
    spec[64] = FrozenSpec::Affine {
        constant: true,
        dependencies: &deps_64,
    };
    spec[96] = FrozenSpec::Affine {
        constant: false,
        dependencies: &deps_96,
    };
    PolarTree::new(&spec).unwrap()
}

fn check_sc_for_type<L: Llr>(
    tree: &PolarTree,
    rule: Rule,
    trav: Traversal,
    finite_a: &[L],
    finite_b: &[L],
    zero_ties: &[L],
    bad_sentinels: &[L],
) {
    let n = tree.len();
    let dec = ScDecoder::new(tree, rule, trav).unwrap();
    let mut ws = dec.workspace::<L>().unwrap();
    let mut out = vec![0u8; n];
    dec.decode_into(finite_a, &mut ws, &mut out).unwrap();

    let mut batch_ws = vec![dec.workspace::<L>().unwrap(); 3];
    let mut batch_ch = Vec::with_capacity(n * 3);
    batch_ch.extend_from_slice(finite_a);
    batch_ch.extend_from_slice(bad_sentinels);
    batch_ch.extend_from_slice(finite_b);
    let mut batch_out = vec![0u8; n * 3];
    let mut batch_res: Vec<Result<DecodeReport, Error>> = vec![Err(Error::UnsupportedRule); 3];
    sc_decode_batch_into(
        &dec,
        &batch_ch,
        &mut batch_ws,
        &mut batch_out,
        &mut batch_res,
    );

    let guard = TrackGuard::start();
    black_box(
        dec.decode_into(black_box(finite_b), &mut ws, &mut out)
            .unwrap(),
    );
    black_box(
        dec.decode_into(black_box(zero_ties), &mut ws, &mut out)
            .unwrap(),
    );
    assert!(matches!(
        dec.decode_into(black_box(bad_sentinels), &mut ws, &mut out),
        Err(Error::EmptySupport { .. })
    ));
    black_box(
        dec.decode_into(black_box(finite_a), &mut ws, &mut out)
            .unwrap(),
    );
    sc_decode_batch_into(
        &dec,
        black_box(&batch_ch),
        &mut batch_ws,
        &mut batch_out,
        &mut batch_res,
    );
    assert_eq!(
        guard.count(),
        0,
        "SC steady-state allocated under {rule:?} {trav:?}"
    );
}

#[test]
fn sc_steady_state_and_batch_allocate_zero() {
    let _lock = ZERO_ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let static_16 = make_static_tree(16);
    let dyn_128 = make_dynamic_tree_128();

    for tree in [&static_16, &dyn_128] {
        let n = tree.len();
        let a_i8: Vec<i8> = (0..n).map(|i| if i % 3 == 0 { -7 } else { 9 }).collect();
        let b_i8: Vec<i8> = (0..n).map(|i| if i % 2 == 0 { 11 } else { -4 }).collect();
        let z_i8 = vec![0i8; n];
        let mut bad_i8 = a_i8.clone();
        bad_i8.fill(127);
        bad_i8[n - 1] = -127;

        let a_i16: Vec<i16> = (0..n).map(|i| if i % 3 == 0 { -70 } else { 90 }).collect();
        let b_i16: Vec<i16> = (0..n).map(|i| if i % 2 == 0 { 110 } else { -40 }).collect();
        let z_i16 = vec![0i16; n];
        let bad_i16 = vec![32_767i16; n];

        let a_f32: Vec<f32> = (0..n)
            .map(|i| if i % 3 == 0 { -2.5 } else { 3.5 })
            .collect();
        let b_f32: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 4.25 } else { -1.5 })
            .collect();
        let z_f32 = vec![0.0f32; n];
        let mut bad_f32 = vec![f32::INFINITY; n];
        bad_f32[0] = f32::NEG_INFINITY;

        for trav in [Traversal::Canonical, Traversal::Fast] {
            check_sc_for_type(tree, Rule::MinSum, trav, &a_i8, &b_i8, &z_i8, &bad_i8);
            check_sc_for_type(tree, Rule::MinSum, trav, &a_i16, &b_i16, &z_i16, &bad_i16);
            check_sc_for_type(tree, Rule::MinSum, trav, &a_f32, &b_f32, &z_f32, &bad_f32);
            check_sc_for_type(tree, Rule::Exact, trav, &a_f32, &b_f32, &z_f32, &bad_f32);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_scl_for_type<L: Llr>(
    tree: &PolarTree,
    list_size: usize,
    rule: Rule,
    trav: Traversal,
    finite_a: &[L],
    finite_b: &[L],
    zero_ties: &[L],
    bad_sentinels: &[L],
) {
    let n = tree.len();
    let dec = SclDecoder::new(tree, list_size, rule, trav).unwrap();
    let mut ws = dec.workspace::<L>().unwrap();
    let mut out = vec![0u8; n];
    dec.decode_into(finite_a, &mut ws, &mut out).unwrap();

    let mut batch_ch = Vec::with_capacity(n * 3);
    batch_ch.extend_from_slice(finite_a);
    batch_ch.extend_from_slice(bad_sentinels);
    batch_ch.extend_from_slice(finite_b);
    let mut batch_out = vec![0u8; n * 3];
    let mut batch_res: Vec<Result<DecodeReport, Error>> = vec![Err(Error::UnsupportedRule); 3];
    scl_decode_batch_into(&dec, &batch_ch, &mut ws, &mut batch_out, &mut batch_res);

    let guard = TrackGuard::start();
    black_box(
        dec.decode_into(black_box(finite_b), &mut ws, &mut out)
            .unwrap(),
    );
    black_box(ws.candidates().count());
    black_box(ws.candidates().rev().count());
    black_box(ws.select(|c| c.u_hat[n - 1] == 0));

    black_box(
        dec.decode_into(black_box(zero_ties), &mut ws, &mut out)
            .unwrap(),
    );
    black_box(
        dec.decode_with_into(black_box(finite_a), &mut ws, &mut out, |_| false)
            .unwrap(),
    );
    black_box(
        dec.decode_with_into(black_box(finite_a), &mut ws, &mut out, |c| {
            c.u_hat.iter().fold(0u8, |acc, &b| acc ^ b) == 0 || !c.u_hat.is_empty()
        })
        .unwrap(),
    );
    assert!(matches!(
        dec.decode_into(black_box(bad_sentinels), &mut ws, &mut out),
        Err(Error::EmptySupport { .. })
    ));
    black_box(
        dec.decode_into(black_box(finite_a), &mut ws, &mut out)
            .unwrap(),
    );
    scl_decode_batch_into(
        &dec,
        black_box(&batch_ch),
        &mut ws,
        &mut batch_out,
        &mut batch_res,
    );
    assert_eq!(
        guard.count(),
        0,
        "SCL steady-state allocated under L={list_size} {rule:?} {trav:?}"
    );
}

#[test]
fn scl_steady_state_and_batch_allocate_zero() {
    let _lock = ZERO_ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let static_128 = make_static_tree(128);
    let dyn_128 = make_dynamic_tree_128();

    for tree in [&static_128, &dyn_128] {
        let n = tree.len();
        let a_i8: Vec<i8> = (0..n).map(|i| if i % 5 == 0 { -6 } else { 8 }).collect();
        let b_i8: Vec<i8> = (0..n).map(|i| if i % 2 == 0 { 4 } else { -3 }).collect();
        let z_i8 = vec![0i8; n];
        let bad_i8 = vec![127i8; n];

        let a_i16: Vec<i16> = (0..n).map(|i| if i % 5 == 0 { -60 } else { 80 }).collect();
        let b_i16: Vec<i16> = (0..n).map(|i| if i % 2 == 0 { 40 } else { -30 }).collect();
        let z_i16 = vec![0i16; n];
        let bad_i16 = vec![32_767i16; n];

        let a_f32: Vec<f32> = (0..n)
            .map(|i| if i % 5 == 0 { -2.0 } else { 3.0 })
            .collect();
        let b_f32: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { 1.5 } else { -1.25 })
            .collect();
        let z_f32 = vec![0.0f32; n];
        let bad_f32 = vec![f32::INFINITY; n];

        for &list_size in &[1usize, 4, 8, 16] {
            for trav in [Traversal::Canonical, Traversal::Fast] {
                check_scl_for_type(
                    tree,
                    list_size,
                    Rule::MinSum,
                    trav,
                    &a_i8,
                    &b_i8,
                    &z_i8,
                    &bad_i8,
                );
                check_scl_for_type(
                    tree,
                    list_size,
                    Rule::MinSum,
                    trav,
                    &a_i16,
                    &b_i16,
                    &z_i16,
                    &bad_i16,
                );
                check_scl_for_type(
                    tree,
                    list_size,
                    Rule::MinSum,
                    trav,
                    &a_f32,
                    &b_f32,
                    &z_f32,
                    &bad_f32,
                );
                check_scl_for_type(
                    tree,
                    list_size,
                    Rule::Exact,
                    trav,
                    &a_f32,
                    &b_f32,
                    &z_f32,
                    &bad_f32,
                );
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn warmed_rayon_pool_sc_batch_par_allocates_zero() {
    let _lock = ZERO_ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tree = make_dynamic_tree_128();
    let sc = ScDecoder::new(&tree, Rule::MinSum, Traversal::Fast).unwrap();

    let frames = 8usize;
    let n = tree.len();
    let mut channels = vec![0i8; frames * n];
    for (i, slot) in channels.iter_mut().enumerate() {
        *slot = if i % 7 == 0 { -9 } else { 7 };
    }
    // Frame 3 intentionally triggers EmptySupport transactionally.
    for slot in &mut channels[3 * n..4 * n] {
        *slot = 127;
    }

    let mut workspaces = vec![sc.workspace::<i8>().unwrap(); frames];
    let mut out_u = vec![0u8; frames * n];
    let mut results: Vec<Result<DecodeReport, Error>> = vec![Err(Error::UnsupportedRule); frames];

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();

    // Warm calling thread and all pool worker threads before zeroing the atomic counter.
    pool.broadcast(|_| {
        TRACK_ALLOCS.with(|c| c.set(true));
    });
    let guard = TrackGuard::start();
    pool.install(|| {
        sc_decode_batch_par_into(&sc, &channels, &mut workspaces, &mut out_u, &mut results);
    });
    pool.broadcast(|_| {});

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    pool.install(|| {
        sc_decode_batch_par_into(
            &sc,
            black_box(&channels),
            &mut workspaces,
            &mut out_u,
            &mut results,
        );
    });
    let sc_par_allocs = guard.count();

    pool.broadcast(|_| {
        TRACK_ALLOCS.with(|c| c.set(false));
    });
    drop(guard);
    assert_eq!(sc_par_allocs, 0, "warmed SC batch_par_into allocated");
    assert!(results[0].is_ok());
    assert!(matches!(results[3], Err(Error::EmptySupport { .. })));

    // Verify scl::decode_batch_par_into executes cleanly inside the dedicated pool.
    let scl = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
    let mut scl_par_out = vec![0u8; frames * n];
    let mut scl_par_res: Vec<Result<DecodeReport, Error>> =
        vec![Err(Error::UnsupportedRule); frames];
    pool.install(|| {
        scl_decode_batch_par_into(&scl, &channels, &mut scl_par_out, &mut scl_par_res).unwrap();
    });

    let mut scl_seq_ws = scl.workspace::<i8>().unwrap();
    let mut scl_seq_out = vec![0u8; frames * n];
    let mut scl_seq_res: Vec<Result<DecodeReport, Error>> =
        vec![Err(Error::UnsupportedRule); frames];
    scl_decode_batch_into(
        &scl,
        &channels,
        &mut scl_seq_ws,
        &mut scl_seq_out,
        &mut scl_seq_res,
    );
    assert_eq!(scl_par_res, scl_seq_res);
    assert_eq!(scl_par_out, scl_seq_out);
}
