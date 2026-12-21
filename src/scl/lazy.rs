//! Stack-lifetime `alpha` / `beta_left` stage banks, per-slot `beta_right` scratch,
//! and chunked copy-on-write `u` history for dynamic affine trees.

use crate::Error;
use crate::alloc_util::{checked_mul, try_vec_filled};
use crate::kernel::xor_assign_u8;
use alloc::vec::Vec;

/// Chunk width (in bytes) for copy-on-write dynamic `u` history storage.
pub(crate) const U_CHUNK: usize = 64;

/// Sentinel indicating that a path holds no assigned bank in a `u` chunk group.
pub(crate) const INVALID_BANK: u16 = u16::MAX;

/// Position of a node relative to its parent in the polar tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChildSide {
    Root,
    Left,
    Right,
}

/// Result of a copy-on-write `u` chunk bank acquisition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CowAlloc {
    Reuse(usize),
    Fresh(usize),
    CopyFrom { dst: usize, src: usize },
}

/// Per-chunk lazy-copy bank reference counts, path pointers, and free stacks for dynamic `u`.
#[derive(Debug)]
pub(crate) struct BankTracker {
    list_size: usize,
    num_groups: usize,
    ptrs: Vec<u16>,
    refs: Vec<u16>,
    free: Vec<u16>,
    free_len: Vec<usize>,
}

impl BankTracker {
    pub(crate) fn new(list_size: usize, num_groups: usize) -> Result<Self, Error> {
        let total = checked_mul(list_size, num_groups)?;
        let ptrs = try_vec_filled(total, INVALID_BANK)?;
        let refs = try_vec_filled(total, 0u16)?;
        let free = try_vec_filled(total, 0u16)?;
        let free_len = try_vec_filled(num_groups, 0usize)?;
        Ok(Self {
            list_size,
            num_groups,
            ptrs,
            refs,
            free,
            free_len,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.ptrs.fill(INVALID_BANK);
        self.refs.fill(0);
        for g in 0..self.num_groups {
            self.free_len[g] = self.list_size;
            let base = g * self.list_size;
            for (i, dst) in self.free[base..base + self.list_size]
                .iter_mut()
                .enumerate()
            {
                let bank = self.list_size - 1 - i;
                *dst = u16::try_from(bank).expect("list_size <= 65535");
            }
        }
    }

    #[inline]
    pub(crate) fn bank(&self, slot: usize, group: usize) -> usize {
        let b = self.ptrs[slot * self.num_groups + group];
        debug_assert_ne!(b, INVALID_BANK);
        usize::from(b)
    }

    pub(crate) fn kill_slot(&mut self, slot: usize) {
        let ptr_base = slot * self.num_groups;
        for g in 0..self.num_groups {
            let b = self.ptrs[ptr_base + g];
            if b != INVALID_BANK {
                self.ptrs[ptr_base + g] = INVALID_BANK;
                let r_idx = g * self.list_size + usize::from(b);
                debug_assert!(self.refs[r_idx] > 0);
                self.refs[r_idx] -= 1;
                if self.refs[r_idx] == 0 {
                    let top = self.free_len[g];
                    self.free[g * self.list_size + top] = b;
                    self.free_len[g] = top + 1;
                }
            }
        }
    }

    pub(crate) fn clone_slot(&mut self, src: usize, dst: usize) {
        let src_base = src * self.num_groups;
        let dst_base = dst * self.num_groups;
        for g in 0..self.num_groups {
            let b = self.ptrs[src_base + g];
            self.ptrs[dst_base + g] = b;
            if b != INVALID_BANK {
                let r_idx = g * self.list_size + usize::from(b);
                self.refs[r_idx] += 1;
            }
        }
    }

    #[inline]
    fn pop_free(&mut self, group: usize) -> u16 {
        let top = self.free_len[group] - 1;
        self.free_len[group] = top;
        let b = self.free[group * self.list_size + top];
        self.refs[group * self.list_size + usize::from(b)] = 1;
        b
    }

    pub(crate) fn acquire_cow(&mut self, slot: usize, group: usize) -> CowAlloc {
        let p_idx = slot * self.num_groups + group;
        let old = self.ptrs[p_idx];
        if old == INVALID_BANK {
            let new_b = self.pop_free(group);
            self.ptrs[p_idx] = new_b;
            return CowAlloc::Fresh(usize::from(new_b));
        }
        let r_idx = group * self.list_size + usize::from(old);
        if self.refs[r_idx] == 1 {
            return CowAlloc::Reuse(usize::from(old));
        }
        self.refs[r_idx] -= 1;
        let new_b = self.pop_free(group);
        self.ptrs[p_idx] = new_b;
        CowAlloc::CopyFrom {
            dst: usize::from(new_b),
            src: usize::from(old),
        }
    }
}

#[inline]
pub(crate) const fn alpha_stage_base(list_size: usize, stage: usize) -> usize {
    list_size * ((1usize << stage) - 1)
}

#[inline]
fn xor_assign_u8_inline(dst: &mut [u8], src: &[u8]) {
    let len = dst.len();
    debug_assert_eq!(len, src.len());
    match (dst, src) {
        ([d], [s]) => *d ^= *s,
        ([d0, d1], [s0, s1]) => {
            let w = u16::from_ne_bytes([*d0, *d1]) ^ u16::from_ne_bytes([*s0, *s1]);
            [*d0, *d1] = w.to_ne_bytes();
        }
        ([d0, d1, d2, d3], [s0, s1, s2, s3]) => {
            let w =
                u32::from_ne_bytes([*d0, *d1, *d2, *d3]) ^ u32::from_ne_bytes([*s0, *s1, *s2, *s3]);
            [*d0, *d1, *d2, *d3] = w.to_ne_bytes();
        }
        (d, s) if len <= 32 => {
            let (d_chunks, _) = d.as_chunks_mut::<8>();
            let (s_chunks, _) = s.as_chunks::<8>();
            for (dc, sc) in d_chunks.iter_mut().zip(s_chunks) {
                *dc = (u64::from_ne_bytes(*dc) ^ u64::from_ne_bytes(*sc)).to_ne_bytes();
            }
        }
        (d, s) => xor_assign_u8(d, s),
    }
}

#[inline]
fn xor_u8_into(dst: &mut [u8], a: &[u8], b: &[u8]) {
    let len = dst.len();
    debug_assert_eq!(len, a.len());
    debug_assert_eq!(len, b.len());
    match (dst, a, b) {
        ([d], [x], [y]) => *d = *x ^ *y,
        ([d0, d1], [x0, x1], [y0, y1]) => {
            let w = u16::from_ne_bytes([*x0, *x1]) ^ u16::from_ne_bytes([*y0, *y1]);
            [*d0, *d1] = w.to_ne_bytes();
        }
        ([d0, d1, d2, d3], [x0, x1, x2, x3], [y0, y1, y2, y3]) => {
            let w =
                u32::from_ne_bytes([*x0, *x1, *x2, *x3]) ^ u32::from_ne_bytes([*y0, *y1, *y2, *y3]);
            [*d0, *d1, *d2, *d3] = w.to_ne_bytes();
        }
        (d, x, y) if len <= 32 => {
            let (d_chunks, _) = d.as_chunks_mut::<8>();
            let (x_chunks, _) = x.as_chunks::<8>();
            let (y_chunks, _) = y.as_chunks::<8>();
            for ((dc, xc), yc) in d_chunks.iter_mut().zip(x_chunks).zip(y_chunks) {
                *dc = (u64::from_ne_bytes(*xc) ^ u64::from_ne_bytes(*yc)).to_ne_bytes();
            }
        }
        (d, x, y) => {
            d.copy_from_slice(x);
            xor_assign_u8(d, y);
        }
    }
}

/// Disjoint mutable view over stack-lifetime `alpha` / `beta` pools and CoW `u` history.
pub(crate) struct LazyBanks<'a, E> {
    pub(crate) len: usize,
    pub(crate) list_size: usize,
    pub(crate) stages: usize,
    pub(crate) root_alpha: &'a [E],
    pub(crate) alpha_data: &'a mut [E],
    pub(crate) alpha_bank: &'a mut [u16],
    pub(crate) beta_left_data: &'a mut [u8],
    pub(crate) beta_right_data: &'a mut [u8],
    pub(crate) beta_bank: &'a mut [u16],
    pub(crate) u_data: &'a mut [u8],
    pub(crate) u_meta: &'a mut BankTracker,
    pub(crate) has_dynamic_pool: bool,
}

impl<E: Copy> LazyBanks<'_, E> {
    #[inline]
    pub(crate) fn read_alpha(&self, slot: usize, stage: usize) -> &[E] {
        if stage == self.stages {
            self.root_alpha
        } else {
            let bank = usize::from(self.alpha_bank[slot * self.stages + stage]);
            let len = 1usize << stage;
            let start = alpha_stage_base(self.list_size, stage) + bank * len;
            &self.alpha_data[start..start + len]
        }
    }

    #[inline]
    pub(crate) fn read_alpha_scalar(&self, slot: usize, stage: usize) -> E {
        self.read_alpha(slot, stage)[0]
    }

    #[inline]
    pub(crate) fn alpha_node_stage<'s>(
        &'s self,
        stage: usize,
        slots: &[u16],
        src_offs: &mut [usize],
    ) -> &'s [E] {
        if stage == self.stages {
            src_offs[..slots.len()].fill(0);
            self.root_alpha
        } else {
            for (&slot_u16, dst) in slots.iter().zip(src_offs) {
                let slot = usize::from(slot_u16);
                let bank = usize::from(self.alpha_bank[slot * self.stages + stage]);
                *dst = bank << stage;
            }
            let base = alpha_stage_base(self.list_size, stage);
            &self.alpha_data[base..base + self.list_size * (1usize << stage)]
        }
    }

    #[inline]
    pub(crate) fn alpha_parent_and_child_mut(
        &mut self,
        slot: usize,
        stage: usize,
    ) -> (&[E], &mut [E]) {
        debug_assert!(stage >= 1 && stage <= self.stages);
        let child_stage = stage - 1;
        let half = 1usize << child_stage;
        #[allow(clippy::cast_possible_truncation)]
        {
            self.alpha_bank[slot * self.stages + child_stage] = slot as u16;
        }
        let dst_offset = alpha_stage_base(self.list_size, child_stage) + slot * half;

        if stage == self.stages {
            (
                self.root_alpha,
                &mut self.alpha_data[dst_offset..dst_offset + half],
            )
        } else {
            let src_bank = usize::from(self.alpha_bank[slot * self.stages + stage]);
            let parent_size = 1usize << stage;
            let split = alpha_stage_base(self.list_size, stage);
            let (lower, upper) = self.alpha_data.split_at_mut(split);
            let src_start = src_bank * parent_size;
            (
                &upper[src_start..src_start + parent_size],
                &mut lower[dst_offset..dst_offset + half],
            )
        }
    }

    #[inline]
    pub(crate) fn prepare_f_batch(
        &mut self,
        stage: usize,
        slots: &[u16],
        src_offs: &mut [usize],
        dst_offs: &mut [usize],
    ) -> (&[E], &mut [E]) {
        debug_assert!(stage >= 1 && stage <= self.stages);
        let child_stage = stage - 1;
        let half = 1usize << child_stage;
        let is_root = stage == self.stages;
        for ((&slot_u16, src_off), dst_off) in slots.iter().zip(src_offs).zip(dst_offs) {
            let slot = usize::from(slot_u16);
            *src_off = if is_root {
                0
            } else {
                usize::from(self.alpha_bank[slot * self.stages + stage]) << stage
            };
            self.alpha_bank[slot * self.stages + child_stage] = slot_u16;
            *dst_off = slot * half;
        }
        let dst_base = alpha_stage_base(self.list_size, child_stage);
        let dst_len = self.list_size * half;
        if is_root {
            (
                self.root_alpha,
                &mut self.alpha_data[dst_base..dst_base + dst_len],
            )
        } else {
            let split = alpha_stage_base(self.list_size, stage);
            let (lower, upper) = self.alpha_data.split_at_mut(split);
            (upper, &mut lower[dst_base..dst_base + dst_len])
        }
    }

    #[inline]
    pub(crate) fn prepare_g_batch(
        &mut self,
        stage: usize,
        slots: &[u16],
        src_offs: &mut [usize],
        beta_offs: &mut [usize],
        dst_offs: &mut [usize],
    ) -> (&[E], &[u8], &mut [E]) {
        debug_assert!(stage >= 1 && stage <= self.stages);
        let child_stage = stage - 1;
        let half = 1usize << child_stage;
        let is_root = stage == self.stages;
        for (((&slot_u16, src_off), beta_off), dst_off) in
            slots.iter().zip(src_offs).zip(beta_offs).zip(dst_offs)
        {
            let slot = usize::from(slot_u16);
            *src_off = if is_root {
                0
            } else {
                usize::from(self.alpha_bank[slot * self.stages + stage]) << stage
            };
            let bb = usize::from(self.beta_bank[slot * self.stages + child_stage]);
            *beta_off = bb * half;
            self.alpha_bank[slot * self.stages + child_stage] = slot_u16;
            *dst_off = slot * half;
        }
        let stage_base = alpha_stage_base(self.list_size, child_stage);
        let stage_len = self.list_size * half;
        let beta_stage = &self.beta_left_data[stage_base..stage_base + stage_len];
        if is_root {
            (
                self.root_alpha,
                beta_stage,
                &mut self.alpha_data[stage_base..stage_base + stage_len],
            )
        } else {
            let split = alpha_stage_base(self.list_size, stage);
            let (lower, upper) = self.alpha_data.split_at_mut(split);
            (
                upper,
                beta_stage,
                &mut lower[stage_base..stage_base + stage_len],
            )
        }
    }

    #[inline]
    pub(crate) fn g_zero_slices_mut(&mut self, slot: usize, stage: usize) -> (&[E], &mut [E]) {
        self.alpha_parent_and_child_mut(slot, stage)
    }

    #[inline]
    pub(crate) fn g_slices_mut(&mut self, slot: usize, stage: usize) -> (&[E], &[u8], &mut [E]) {
        debug_assert!(stage >= 1 && stage <= self.stages);
        let child_stage = stage - 1;
        let half = 1usize << child_stage;
        let beta_bank = usize::from(self.beta_bank[slot * self.stages + child_stage]);
        let stage_base = alpha_stage_base(self.list_size, child_stage);
        let beta_start = stage_base + beta_bank * half;
        let beta_left = &self.beta_left_data[beta_start..beta_start + half];

        #[allow(clippy::cast_possible_truncation)]
        {
            self.alpha_bank[slot * self.stages + child_stage] = slot as u16;
        }
        let dst_offset = stage_base + slot * half;

        if stage == self.stages {
            (
                self.root_alpha,
                beta_left,
                &mut self.alpha_data[dst_offset..dst_offset + half],
            )
        } else {
            let src_bank = usize::from(self.alpha_bank[slot * self.stages + stage]);
            let parent_size = 1usize << stage;
            let split = alpha_stage_base(self.list_size, stage);
            let (lower, upper) = self.alpha_data.split_at_mut(split);
            let src_start = src_bank * parent_size;
            (
                &upper[src_start..src_start + parent_size],
                beta_left,
                &mut lower[dst_offset..dst_offset + half],
            )
        }
    }

    #[inline]
    fn writable_beta_target(
        &mut self,
        slot: usize,
        node_stage: usize,
        side: ChildSide,
    ) -> &mut [u8] {
        let size = 1usize << node_stage;
        match side {
            ChildSide::Left => {
                #[allow(clippy::cast_possible_truncation)]
                {
                    self.beta_bank[slot * self.stages + node_stage] = slot as u16;
                }
                let start = alpha_stage_base(self.list_size, node_stage) + slot * size;
                &mut self.beta_left_data[start..start + size]
            }
            ChildSide::Right | ChildSide::Root => {
                let start = slot * self.len;
                &mut self.beta_right_data[start..start + size]
            }
        }
    }

    #[inline]
    pub(crate) fn write_leaf_beta(&mut self, slot: usize, side: ChildSide, bit: u8) {
        self.writable_beta_target(slot, 0, side)[0] = bit;
    }

    #[inline]
    pub(crate) fn write_fast_node_beta(
        &mut self,
        slot: usize,
        node_stage: usize,
        side: ChildSide,
        bytes: &[u8],
    ) {
        self.writable_beta_target(slot, node_stage, side)
            .copy_from_slice(bytes);
    }

    #[inline]
    pub(crate) fn write_fast_node_beta_fill(
        &mut self,
        slot: usize,
        node_stage: usize,
        side: ChildSide,
        bit: u8,
    ) {
        self.writable_beta_target(slot, node_stage, side).fill(bit);
    }

    #[inline]
    pub(crate) fn write_fast_node_beta_xor1(
        &mut self,
        slot: usize,
        node_stage: usize,
        side: ChildSide,
        bytes: &[u8],
    ) {
        for (dst, &src) in self
            .writable_beta_target(slot, node_stage, side)
            .iter_mut()
            .zip(bytes)
        {
            *dst = src ^ 1;
        }
    }

    #[inline]
    pub(crate) fn write_fast_node_beta_group<const G: usize>(
        &mut self,
        slot: usize,
        node_stage: usize,
        side: ChildSide,
        bytes: &[u8],
        flips: [u8; G],
    ) {
        for (j, (dst, &src)) in self
            .writable_beta_target(slot, node_stage, side)
            .iter_mut()
            .zip(bytes)
            .enumerate()
        {
            *dst = src ^ flips[j & (G - 1)];
        }
    }

    #[inline]
    pub(crate) fn combine_to_parent(&mut self, slot: usize, stage: usize, side: ChildSide) {
        debug_assert!(stage >= 1 && stage <= self.stages);
        let size = 1usize << stage;
        let half = size >> 1;
        let child_stage = stage - 1;
        let src_bank = usize::from(self.beta_bank[slot * self.stages + child_stage]);
        let src_l_start = alpha_stage_base(self.list_size, child_stage) + src_bank * half;

        match side {
            ChildSide::Left => {
                #[allow(clippy::cast_possible_truncation)]
                {
                    self.beta_bank[slot * self.stages + stage] = slot as u16;
                }
                let split = alpha_stage_base(self.list_size, stage);
                let (lower, upper) = self.beta_left_data.split_at_mut(split);
                let src_l = &lower[src_l_start..src_l_start + half];
                let right_start = slot * self.len;
                let src_r = &self.beta_right_data[right_start..right_start + half];
                let dst = &mut upper[slot * size..slot * size + size];
                let (dst_l, dst_r) = dst.split_at_mut(half);
                xor_u8_into(dst_l, src_l, src_r);
                dst_r.copy_from_slice(src_r);
            }
            ChildSide::Right | ChildSide::Root => {
                let src_l = &self.beta_left_data[src_l_start..src_l_start + half];
                let dst_start = slot * self.len;
                let dst = &mut self.beta_right_data[dst_start..dst_start + size];
                dst.copy_within(0..half, half);
                xor_assign_u8_inline(&mut dst[..half], src_l);
            }
        }
    }

    #[inline]
    pub(crate) fn combine_zero_left_to_parent(
        &mut self,
        slot: usize,
        stage: usize,
        side: ChildSide,
    ) {
        debug_assert!(stage >= 1 && stage <= self.stages);
        let size = 1usize << stage;
        let half = size >> 1;
        let right_start = slot * self.len;

        match side {
            ChildSide::Left => {
                #[allow(clippy::cast_possible_truncation)]
                {
                    self.beta_bank[slot * self.stages + stage] = slot as u16;
                }
                let dst_start = alpha_stage_base(self.list_size, stage) + slot * size;
                let src_r = &self.beta_right_data[right_start..right_start + half];
                let (dst_l, dst_r) =
                    self.beta_left_data[dst_start..dst_start + size].split_at_mut(half);
                dst_l.copy_from_slice(src_r);
                dst_r.copy_from_slice(src_r);
            }
            ChildSide::Right | ChildSide::Root => {
                self.beta_right_data[right_start..right_start + size].copy_within(0..half, half);
            }
        }
    }

    #[inline]
    pub(crate) fn read_root_beta(&self, slot: usize, dst: &mut [u8]) {
        let start = slot * self.len;
        dst.copy_from_slice(&self.beta_right_data[start..start + self.len]);
    }

    #[inline]
    pub(crate) fn read_u_bit(&self, slot: usize, coord: usize) -> u8 {
        debug_assert!(self.has_dynamic_pool);
        let chunk = coord >> 6;
        let off = coord & 63;
        let bank = self.u_meta.bank(slot, chunk);
        let chunk_stride = self.list_size * U_CHUNK;
        self.u_data[chunk * chunk_stride + bank * U_CHUNK + off]
    }

    fn writable_u_chunk(&mut self, slot: usize, chunk: usize, full_overwrite: bool) -> &mut [u8] {
        let chunk_stride = self.list_size * U_CHUNK;
        let chunk_slice = &mut self.u_data[chunk * chunk_stride..(chunk + 1) * chunk_stride];
        let bank = match self.u_meta.acquire_cow(slot, chunk) {
            CowAlloc::Reuse(b) => b,
            CowAlloc::Fresh(b) => {
                if !full_overwrite {
                    chunk_slice[b * U_CHUNK..(b + 1) * U_CHUNK].fill(0);
                }
                b
            }
            CowAlloc::CopyFrom { dst, src } => {
                if !full_overwrite {
                    chunk_slice.copy_within(src * U_CHUNK..(src + 1) * U_CHUNK, dst * U_CHUNK);
                }
                dst
            }
        };
        &mut chunk_slice[bank * U_CHUNK..(bank + 1) * U_CHUNK]
    }

    #[inline]
    pub(crate) fn write_u_bit(&mut self, slot: usize, coord: usize, bit: u8) {
        debug_assert!(self.has_dynamic_pool);
        let chunk = coord >> 6;
        let off = coord & 63;
        self.writable_u_chunk(slot, chunk, false)[off] = bit;
    }

    pub(crate) fn write_u_slice(&mut self, slot: usize, start: usize, bits: &[u8]) {
        debug_assert!(self.has_dynamic_pool);
        let mut pos = 0usize;
        while pos < bits.len() {
            let global = start + pos;
            let chunk = global >> 6;
            let in_chunk = global & 63;
            let take = (U_CHUNK - in_chunk).min(bits.len() - pos);
            let full = take == U_CHUNK;
            let dst = self.writable_u_chunk(slot, chunk, full);
            dst[in_chunk..in_chunk + take].copy_from_slice(&bits[pos..pos + take]);
            pos += take;
        }
    }

    #[inline]
    pub(crate) fn kill_path(&mut self, slot: usize) {
        if self.has_dynamic_pool {
            self.u_meta.kill_slot(slot);
        }
    }

    #[inline]
    pub(crate) fn clone_path(&mut self, src: usize, dst: usize) {
        if self.stages > 0 {
            let src_off = src * self.stages;
            let dst_off = dst * self.stages;
            self.alpha_bank
                .copy_within(src_off..src_off + self.stages, dst_off);
            self.beta_bank
                .copy_within(src_off..src_off + self.stages, dst_off);
        }
        if self.has_dynamic_pool {
            self.u_meta.clone_slot(src, dst);
        }
    }
}
