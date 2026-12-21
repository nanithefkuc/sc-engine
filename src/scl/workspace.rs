//! Preallocated workspace storage for SCL and Fast-SSCL decoding.

use crate::alloc_util::{checked_mul, try_vec_capacity, try_vec_filled};
use crate::arith::LlrKind;
use crate::scl::candidate::{Candidate, Candidates};
use crate::scl::lazy::{BankTracker, LazyBanks, U_CHUNK};
use crate::{Error, PathMetric, Rule};
use alloc::vec::Vec;
use core::marker::PhantomData;
use softmetric::llr::Llr;

/// Traceback entry for speculative Fast-SSCL `Rate1` / `SPC` bit flips.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TraceNode {
    pub(crate) prev: u32,
    pub(crate) coord: u32,
}

/// Candidate metadata in leaf / `Rate0` / `Rep` fork scratch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ForkItem<P> {
    pub(crate) pm: P,
    pub(crate) parent_slot: u16,
    pub(crate) parent_lex: u16,
    pub(crate) bit: u8,
}

/// Surviving speculative candidate inside `Rate1` / `SPC`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FastCand<P> {
    pub(crate) pm: P,
    pub(crate) p_idx: usize,
    pub(crate) slot: u16,
    pub(crate) trace: u32,
    pub(crate) pivot_flipped: bool,
}

/// Generated speculative child inside `Rate1` / `SPC`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GenCand<P> {
    pub(crate) pm: P,
    pub(crate) p_idx: usize,
    pub(crate) slot: u16,
    pub(crate) prev_trace: u32,
    pub(crate) flip_coord: u32,
    pub(crate) pivot_flipped: bool,
}

/// Shared staging buffer for M6.2 survivor path cloning and killing.
#[derive(Debug)]
pub(crate) struct M62Plan<P> {
    pub(crate) parents: Vec<u16>,
    pub(crate) pms: Vec<P>,
    pub(crate) bits: Vec<u8>,
    pub(crate) new_lex: Vec<u16>,
    pub(crate) targets: Vec<u16>,
}

/// Scratch buffers for leaf / `Rate0` / `Rep` pruning and ordering.
#[derive(Debug)]
pub(crate) struct ForkScratch<P> {
    pub(crate) items: Vec<ForkItem<P>>,
    pub(crate) order: Vec<usize>,
    pub(crate) lex_order: Vec<usize>,
}

/// Scratch buffers for speculative Fast-SSCL `Rate1` and `SPC` decoding.
#[derive(Debug)]
pub(crate) struct FastScratch<P> {
    pub(crate) hard_u_buf: Vec<u8>,
    pub(crate) beta_buf: Vec<u8>,
    pub(crate) req_parity: Vec<u8>,
    pub(crate) mags: Vec<(P, u32)>,
    pub(crate) mag_scratch: Vec<(P, u32)>,
    pub(crate) curr: Vec<FastCand<P>>,
    pub(crate) next_gen: Vec<GenCand<P>>,
    pub(crate) trace: Vec<TraceNode>,
    pub(crate) order: Vec<usize>,
}

/// Backing storage for stack-lifetime `alpha` / `beta` pools and chunked CoW `u` history.
#[derive(Debug)]
pub(crate) struct LazyStorage<E> {
    pub(crate) len: usize,
    pub(crate) list_size: usize,
    pub(crate) stages: usize,
    pub(crate) has_dynamic_pool: bool,
    pub(crate) root_alpha: Vec<E>,
    pub(crate) alpha_data: Vec<E>,
    pub(crate) alpha_bank: Vec<u16>,
    pub(crate) beta_left_data: Vec<u8>,
    pub(crate) beta_right_data: Vec<u8>,
    pub(crate) beta_bank: Vec<u16>,
    pub(crate) u_data: Vec<u8>,
    pub(crate) u_meta: BankTracker,
}

impl<E> LazyStorage<E> {
    pub(crate) fn banks_mut(&mut self) -> LazyBanks<'_, E> {
        LazyBanks {
            len: self.len,
            list_size: self.list_size,
            stages: self.stages,
            root_alpha: &self.root_alpha,
            alpha_data: &mut self.alpha_data,
            alpha_bank: &mut self.alpha_bank,
            beta_left_data: &mut self.beta_left_data,
            beta_right_data: &mut self.beta_right_data,
            beta_bank: &mut self.beta_bank,
            u_data: &mut self.u_data,
            u_meta: &mut self.u_meta,
            has_dynamic_pool: self.has_dynamic_pool,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        if self.has_dynamic_pool {
            self.u_meta.reset();
        }
    }
}

/// Active frontier metrics, slot bookkeeping, and scratch buffers.
#[derive(Debug)]
pub(crate) struct PathState<P> {
    pub(crate) list_size: usize,
    pub(crate) path_pm: Vec<P>,
    pub(crate) path_lex_rank: Vec<u16>,
    pub(crate) active_slots: Vec<u16>,
    pub(crate) free_slots: Vec<u16>,
    pub(crate) slot_child_count: Vec<u16>,
    pub(crate) slot_reused: Vec<bool>,
    pub(crate) u_scratch: Vec<u8>,
    pub(crate) m62: M62Plan<P>,
    pub(crate) fork: ForkScratch<P>,
    pub(crate) fast: FastScratch<P>,
}

impl<P: Copy> PathState<P> {
    pub(crate) fn reset(&mut self, zero_pm: P) {
        self.active_slots.clear();
        self.active_slots.push(0);
        self.free_slots.clear();
        for b in (1..self.list_size).rev() {
            self.free_slots
                .push(u16::try_from(b).expect("list_size <= 65535"));
        }
        self.slot_child_count.fill(0);
        self.slot_reused.fill(false);
        self.path_pm[0] = zero_pm;
        self.path_lex_rank[0] = 0;
    }

    /// Execute strict M6.2 path killing, in-place reuse, cloning, and dense `lex_rank` update.
    ///
    /// Expects `m62.parents[0..count]`, `m62.pms[0..count]`, and `m62.new_lex[0..count]`
    /// to be populated; fills `m62.targets[0..count]` and updates `active_slots`.
    /// Callers must perform CoW buffer writes only after this returns.
    pub(crate) fn commit_m62<E: Copy>(&mut self, banks: &mut LazyBanks<'_, E>, count: usize) {
        if self.list_size <= 64 {
            let mut kept_mask = 0u64;
            let mut reused_mask = 0u64;
            for &parent in &self.m62.parents[..count] {
                kept_mask |= 1u64 << parent;
            }
            for &slot in &self.active_slots {
                if (kept_mask & (1u64 << slot)) == 0 {
                    banks.kill_path(usize::from(slot));
                    self.free_slots.push(slot);
                }
            }
            self.active_slots.clear();
            for i in 0..count {
                let parent = self.m62.parents[i];
                let p_bit = 1u64 << parent;
                let dst = if (reused_mask & p_bit) == 0 {
                    reused_mask |= p_bit;
                    parent
                } else {
                    let new_slot = self.free_slots.pop().expect("active paths <= list_size");
                    banks.clone_path(usize::from(parent), usize::from(new_slot));
                    new_slot
                };
                self.m62.targets[i] = dst;
                self.active_slots.push(dst);
                let d_idx = usize::from(dst);
                self.path_pm[d_idx] = self.m62.pms[i];
                self.path_lex_rank[d_idx] = self.m62.new_lex[i];
            }
            return;
        }

        for &slot in &self.active_slots {
            let idx = usize::from(slot);
            self.slot_child_count[idx] = 0;
            self.slot_reused[idx] = false;
        }
        for &parent in &self.m62.parents[..count] {
            self.slot_child_count[usize::from(parent)] += 1;
        }
        for &slot in &self.active_slots {
            let idx = usize::from(slot);
            if self.slot_child_count[idx] == 0 {
                banks.kill_path(idx);
                self.free_slots.push(slot);
            }
        }
        self.active_slots.clear();
        for i in 0..count {
            let parent = self.m62.parents[i];
            let p_idx = usize::from(parent);
            let dst = if !self.slot_reused[p_idx] {
                self.slot_reused[p_idx] = true;
                parent
            } else {
                let new_slot = self.free_slots.pop().expect("active paths <= list_size");
                banks.clone_path(p_idx, usize::from(new_slot));
                new_slot
            };
            self.m62.targets[i] = dst;
            self.active_slots.push(dst);
            let d_idx = usize::from(dst);
            self.path_pm[d_idx] = self.m62.pms[i];
            self.path_lex_rank[d_idx] = self.m62.new_lex[i];
        }
    }
}

/// Typed lazy-copy pools and frontier state for either `i32` or `f32` internal decoding.
#[derive(Debug)]
pub(crate) struct TypedWorkspace<E, P> {
    pub(crate) lazy: LazyStorage<E>,
    pub(crate) state: PathState<P>,
}

impl<E: Copy, P: Copy> TypedWorkspace<E, P> {
    fn new(
        len: usize,
        stages: usize,
        list_size: usize,
        rule: Rule,
        has_dynamic_pool: bool,
        zero_e: E,
        zero_p: P,
    ) -> Result<Self, Error> {
        let root_alpha = try_vec_filled(len, zero_e)?;
        let stage_len = checked_mul(list_size, len - 1)?;
        let alpha_data = try_vec_filled(stage_len, zero_e)?;
        let bank_len = checked_mul(list_size, stages)?;
        let alpha_bank = try_vec_filled(bank_len, 0u16)?;

        let beta_left_data = try_vec_filled(stage_len, 0u8)?;
        let beta_right_len = checked_mul(list_size, len)?;
        let beta_right_data = try_vec_filled(beta_right_len, 0u8)?;
        let beta_bank = try_vec_filled(bank_len, 0u16)?;

        let num_chunks = if has_dynamic_pool {
            len.div_ceil(U_CHUNK)
        } else {
            0
        };
        let u_banks = checked_mul(list_size, num_chunks)?;
        let u_len = checked_mul(u_banks, U_CHUNK)?;
        let u_data = try_vec_filled(u_len, 0u8)?;
        let u_meta = BankTracker::new(list_size, num_chunks)?;
        let u_scratch = if has_dynamic_pool {
            try_vec_filled(len, 0u8)?
        } else {
            Vec::new()
        };

        let path_pm = try_vec_filled(list_size, zero_p)?;
        let path_lex_rank = try_vec_filled(list_size, 0u16)?;
        let active_slots = try_vec_capacity(list_size)?;
        let free_slots = try_vec_capacity(list_size)?;
        let slot_child_count = try_vec_filled(list_size, 0u16)?;
        let slot_reused = try_vec_filled(list_size, false)?;

        let m62 = M62Plan {
            parents: try_vec_filled(list_size, 0u16)?,
            pms: try_vec_filled(list_size, zero_p)?,
            bits: try_vec_filled(list_size, 0u8)?,
            new_lex: try_vec_filled(list_size, 0u16)?,
            targets: try_vec_filled(list_size, 0u16)?,
        };

        let two_l = checked_mul(2, list_size)?;
        let fork = ForkScratch {
            items: try_vec_capacity(two_l)?,
            order: try_vec_capacity(two_l)?,
            lex_order: try_vec_capacity(list_size)?,
        };

        let fast_max_m = if rule == Rule::MinSum && len >= 2 {
            len
        } else {
            0
        };
        let fast_max_k = if fast_max_m > 0 {
            (list_size - 1).min(fast_max_m)
        } else {
            0
        };
        let fast_max_r = if fast_max_m > 0 {
            (list_size + 1).min(fast_max_m)
        } else {
            0
        };
        let fast_buf_len = checked_mul(list_size, fast_max_m)?;
        let fast_mags_len = checked_mul(list_size, fast_max_r)?;
        let fast_trace_cap = checked_mul(list_size, fast_max_k)?;

        let fast = FastScratch {
            hard_u_buf: try_vec_filled(fast_buf_len, 0u8)?,
            beta_buf: try_vec_filled(fast_buf_len, 0u8)?,
            req_parity: if fast_max_m > 0 {
                try_vec_filled(list_size, 0u8)?
            } else {
                Vec::new()
            },
            mags: try_vec_filled(fast_mags_len, (zero_p, 0u32))?,
            mag_scratch: try_vec_filled(fast_max_m, (zero_p, 0u32))?,
            curr: if fast_max_m > 0 {
                try_vec_capacity(list_size)?
            } else {
                Vec::new()
            },
            next_gen: if fast_max_m > 0 {
                try_vec_capacity(two_l)?
            } else {
                Vec::new()
            },
            trace: if fast_trace_cap > 0 {
                try_vec_capacity(fast_trace_cap)?
            } else {
                Vec::new()
            },
            order: if fast_max_m > 0 {
                try_vec_capacity(list_size)?
            } else {
                Vec::new()
            },
        };

        Ok(Self {
            lazy: LazyStorage {
                len,
                list_size,
                stages,
                has_dynamic_pool,
                root_alpha,
                alpha_data,
                alpha_bank,
                beta_left_data,
                beta_right_data,
                beta_bank,
                u_data,
                u_meta,
            },
            state: PathState {
                list_size,
                path_pm,
                path_lex_rank,
                active_slots,
                free_slots,
                slot_child_count,
                slot_reused,
                u_scratch,
                m62,
                fork,
                fast,
            },
        })
    }
}

/// Dispatched internal workspace core matching the input LLR precision.
#[derive(Debug)]
pub(crate) enum WorkspaceCore {
    I16(TypedWorkspace<i16, u64>),
    I32(TypedWorkspace<i32, u64>),
    F32(TypedWorkspace<f32, f64>),
}

/// Preallocated reusable workspace for [`crate::scl::SclDecoder`].
///
/// Holds Tal–Vardy lazy-copy `alpha` and `beta` stage pools, optional chunked
/// copy-on-write `u` history for dynamic affine trees, Fast-SSCL scratch buffers,
/// and materialized final candidates.
#[derive(Debug)]
pub struct SclWorkspace<L: Llr> {
    pub(crate) len: usize,
    pub(crate) list_size: usize,
    pub(crate) rule: Rule,
    pub(crate) kind: LlrKind,
    pub(crate) has_dynamic_pool: bool,
    pub(crate) core: WorkspaceCore,
    pub(crate) final_u: Vec<u8>,
    pub(crate) final_x: Vec<u8>,
    pub(crate) final_metrics: Vec<PathMetric>,
    pub(crate) valid_candidates: usize,
    _marker: PhantomData<fn() -> L>,
}

impl<L: Llr> SclWorkspace<L> {
    pub(crate) fn new(
        len: usize,
        stages: usize,
        list_size: usize,
        rule: Rule,
        kind: LlrKind,
        has_dynamic_pool: bool,
    ) -> Result<Self, Error> {
        let core = if kind.fits_i16_internal(len) {
            WorkspaceCore::I16(TypedWorkspace::new(
                len,
                stages,
                list_size,
                rule,
                has_dynamic_pool,
                0i16,
                0u64,
            )?)
        } else {
            match kind {
                LlrKind::I8 | LlrKind::I16 => WorkspaceCore::I32(TypedWorkspace::new(
                    len,
                    stages,
                    list_size,
                    rule,
                    has_dynamic_pool,
                    0i32,
                    0u64,
                )?),
                LlrKind::F32 => WorkspaceCore::F32(TypedWorkspace::new(
                    len,
                    stages,
                    list_size,
                    rule,
                    has_dynamic_pool,
                    0.0f32,
                    0.0f64,
                )?),
            }
        };

        let final_bytes = checked_mul(list_size, len)?;
        let final_u = try_vec_filled(final_bytes, 0u8)?;
        let final_x = try_vec_filled(final_bytes, 0u8)?;
        let final_metrics = try_vec_filled(list_size, PathMetric::Integer(0))?;

        Ok(Self {
            len,
            list_size,
            rule,
            kind,
            has_dynamic_pool,
            core,
            final_u,
            final_x,
            final_metrics,
            valid_candidates: 0,
            _marker: PhantomData,
        })
    }

    /// Iterate over surviving decoded candidates from the most recent successful list decode.
    ///
    /// Returns an empty iterator before any decode or after an [`Error::EmptySupport`] failure.
    #[inline]
    #[must_use]
    pub fn candidates(&self) -> Candidates<'_> {
        Candidates::new(
            self.len,
            self.valid_candidates,
            &self.final_u,
            &self.final_x,
            &self.final_metrics,
        )
    }

    /// Return the lowest-ranked surviving candidate satisfying `check`, if any.
    #[inline]
    pub fn select<'a>(
        &'a self,
        mut check: impl FnMut(Candidate<'a>) -> bool,
    ) -> Option<Candidate<'a>> {
        self.candidates().find(|&cand| check(cand))
    }

    #[inline]
    pub(crate) fn candidate_u(&self, rank: usize) -> &[u8] {
        let start = rank * self.len;
        &self.final_u[start..start + self.len]
    }

    #[inline]
    pub(crate) fn candidate_metric(&self, rank: usize) -> PathMetric {
        self.final_metrics[rank]
    }
}
