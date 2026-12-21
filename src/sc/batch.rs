//! Sequential and Rayon-parallel batch decoding entry points for [`super::ScDecoder`].

use super::decoder::ScDecoder;
use super::workspace::ScWorkspace;
use crate::arith::LlrKind;
use crate::{DecodeReport, Error};
use softmetric::llr::Llr;

#[track_caller]
fn validate_batch<L: Llr>(
    decoder: &ScDecoder<'_>,
    channels: &[L],
    workspaces: &[ScWorkspace<L>],
    out_u: &[u8],
    results: &[Result<DecodeReport, Error>],
) {
    let n = decoder.tree().len();
    let frames = results.len();
    let expected_elems = frames
        .checked_mul(n)
        .expect("ScDecoder batch: frame count * block length overflows usize");

    assert_eq!(
        channels.len(),
        expected_elems,
        "ScDecoder batch: channels length {} does not match frames ({frames}) * block length ({n})",
        channels.len()
    );
    assert_eq!(
        out_u.len(),
        expected_elems,
        "ScDecoder batch: out_u length {} does not match frames ({frames}) * block length ({n})",
        out_u.len()
    );
    assert_eq!(
        workspaces.len(),
        frames,
        "ScDecoder batch: workspaces length {} does not match results length {frames}",
        workspaces.len()
    );

    let kind = LlrKind::of::<L>();
    for (idx, ws) in workspaces.iter().enumerate() {
        decoder.validate_workspace(ws, kind, Some(idx));
    }
}

/// Decode a contiguous batch of `frames = results.len()` frames sequentially.
///
/// Each frame runs transactionally into its paired workspace and `out_u` slice:
/// if frame `i` returns `Err(Error::EmptySupport { .. })`, `out_u` for frame `i`
/// is left unmodified and `workspaces[i].u_hat()` / `workspaces[i].x_hat()`
/// return `None`, while remaining frames continue decoding.
///
/// # Panics
///
/// Panics upfront (before mutating any workspace, `out_u`, or `results`) if
/// `results.len() * decoder.tree().len()` overflows `usize`, if `channels.len()`
/// or `out_u.len()` differs from `results.len() * decoder.tree().len()`, if
/// `workspaces.len() != results.len()`, or if any workspace does not match
/// `(decoder.tree().len(), decoder.rule(), L)`.
#[track_caller]
pub fn decode_batch_into<L: Llr>(
    decoder: &ScDecoder<'_>,
    channels: &[L],
    workspaces: &mut [ScWorkspace<L>],
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
) {
    validate_batch(decoder, channels, workspaces, out_u, results);
    if results.is_empty() {
        return;
    }
    let n = decoder.tree().len();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let mut processed = 0usize;
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if decoder.rule() == crate::Rule::MinSum && !decoder.tree().has_dynamic() {
        let kind = LlrKind::of::<L>();
        match crate::kernel::x86_token() {
            #[cfg(feature = "simd512")]
            crate::kernel::X86Token::V4(t) if kind == LlrKind::I8 && n <= 256 => {
                while processed + 32 <= results.len() {
                    let end = processed + 32;
                    if crate::kernel::sc_soa::try_sc_batch_i16_v4(
                        t,
                        decoder.tree(),
                        decoder.traversal(),
                        &channels[processed * n..end * n],
                        &mut workspaces[processed..end],
                        &mut out_u[processed * n..end * n],
                        &mut results[processed..end],
                    ) {
                        processed = end;
                    } else {
                        break;
                    }
                }
            }
            #[cfg(feature = "simd512")]
            crate::kernel::X86Token::V4(t) if kind == LlrKind::F32 && n <= 256 => {
                while processed + 16 <= results.len() {
                    let end = processed + 16;
                    if crate::kernel::sc_soa::try_sc_batch_f32_v4(
                        t,
                        decoder.tree(),
                        decoder.traversal(),
                        &channels[processed * n..end * n],
                        &mut workspaces[processed..end],
                        &mut out_u[processed * n..end * n],
                        &mut results[processed..end],
                    ) {
                        processed = end;
                    } else {
                        break;
                    }
                }
            }
            crate::kernel::X86Token::V3(t) if kind == LlrKind::I8 && n <= 512 => {
                while processed + 16 <= results.len() {
                    let end = processed + 16;
                    if crate::kernel::sc_soa::try_sc_batch_i16_v3(
                        t,
                        decoder.tree(),
                        decoder.traversal(),
                        &channels[processed * n..end * n],
                        &mut workspaces[processed..end],
                        &mut out_u[processed * n..end * n],
                        &mut results[processed..end],
                    ) {
                        processed = end;
                    } else {
                        break;
                    }
                }
            }
            crate::kernel::X86Token::V3(t) if kind == LlrKind::F32 && n <= 512 => {
                while processed + 8 <= results.len() {
                    let end = processed + 8;
                    if crate::kernel::sc_soa::try_sc_batch_f32_v3(
                        t,
                        decoder.tree(),
                        decoder.traversal(),
                        &channels[processed * n..end * n],
                        &mut workspaces[processed..end],
                        &mut out_u[processed * n..end * n],
                        &mut results[processed..end],
                    ) {
                        processed = end;
                    } else {
                        break;
                    }
                }
            }
            _ => {}
        }
        #[cfg(feature = "simd512")]
        if let crate::kernel::X86Token::V4(t) = crate::kernel::x86_token()
            && n > 256
            && n <= 512
        {
            if kind == LlrKind::I8 {
                while processed + 16 <= results.len() {
                    let end = processed + 16;
                    if crate::kernel::sc_soa::try_sc_batch_i16_v3(
                        t.v3(),
                        decoder.tree(),
                        decoder.traversal(),
                        &channels[processed * n..end * n],
                        &mut workspaces[processed..end],
                        &mut out_u[processed * n..end * n],
                        &mut results[processed..end],
                    ) {
                        processed = end;
                    } else {
                        break;
                    }
                }
            } else if kind == LlrKind::F32 {
                while processed + 8 <= results.len() {
                    let end = processed + 8;
                    if crate::kernel::sc_soa::try_sc_batch_f32_v3(
                        t.v3(),
                        decoder.tree(),
                        decoder.traversal(),
                        &channels[processed * n..end * n],
                        &mut workspaces[processed..end],
                        &mut out_u[processed * n..end * n],
                        &mut results[processed..end],
                    ) {
                        processed = end;
                    } else {
                        break;
                    }
                }
            }
        }
    }
    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
    let processed = 0usize;

    for (((ch, ws), u), res) in channels[processed * n..]
        .chunks_exact(n)
        .zip(&mut workspaces[processed..])
        .zip(out_u[processed * n..].chunks_exact_mut(n))
        .zip(&mut results[processed..])
    {
        *res = decoder.decode_frame_validated(ch, ws, u);
    }
}

/// Decode a contiguous batch of `frames = results.len()` frames in parallel using Rayon.
///
/// Shares the exact upfront validation and per-frame transactional guarantees of
/// [`decode_batch_into`].
///
/// # Panics
///
/// Panics upfront (before mutating any workspace, `out_u`, or `results`) under the
/// same conditions as [`decode_batch_into`].
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
#[track_caller]
pub fn decode_batch_par_into<L: Llr + Sync>(
    decoder: &ScDecoder<'_>,
    channels: &[L],
    workspaces: &mut [ScWorkspace<L>],
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
) {
    use rayon::prelude::*;

    validate_batch(decoder, channels, workspaces, out_u, results);
    if results.is_empty() {
        return;
    }
    let n = decoder.tree().len();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let chunk_frames = if decoder.rule() == crate::Rule::MinSum && !decoder.tree().has_dynamic() {
        let kind = LlrKind::of::<L>();
        match (crate::kernel::x86_token(), kind) {
            #[cfg(feature = "simd512")]
            (crate::kernel::X86Token::V4(_), LlrKind::I8) if n <= 256 => 32usize,
            #[cfg(feature = "simd512")]
            (crate::kernel::X86Token::V4(_), LlrKind::I8) if n <= 512 => 16usize,
            #[cfg(feature = "simd512")]
            (crate::kernel::X86Token::V4(_), LlrKind::F32) if n <= 256 => 16usize,
            #[cfg(feature = "simd512")]
            (crate::kernel::X86Token::V4(_), LlrKind::F32) if n <= 512 => 8usize,
            (crate::kernel::X86Token::V3(_), LlrKind::I8) if n <= 512 => 16usize,
            (crate::kernel::X86Token::V3(_), LlrKind::F32) if n <= 512 => 8usize,
            _ => 1usize,
        }
    } else {
        1usize
    };
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if chunk_frames > 1 && results.len() >= chunk_frames {
        channels
            .par_chunks(chunk_frames * n)
            .zip(workspaces.par_chunks_mut(chunk_frames))
            .zip(out_u.par_chunks_mut(chunk_frames * n))
            .zip(results.par_chunks_mut(chunk_frames))
            .for_each(|(((ch, ws), u), res)| {
                decode_batch_into(decoder, ch, ws, u, res);
            });
        return;
    }
    channels
        .par_chunks_exact(n)
        .zip(workspaces.par_iter_mut())
        .zip(out_u.par_chunks_exact_mut(n))
        .zip(results.par_iter_mut())
        .for_each(|(((ch, ws), u), res)| {
            *res = decoder.decode_frame_validated(ch, ws, u);
        });
}
