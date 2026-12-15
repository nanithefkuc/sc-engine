//! Sequential and parallel batch decoding helpers for [`crate::scl::SclDecoder`].

use crate::scl::decoder::SclDecoder;
use crate::scl::workspace::SclWorkspace;
use crate::{DecodeReport, Error};
use softmetric::llr::Llr;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[track_caller]
fn validate_batch_slices(n: usize, channels_len: usize, out_u_len: usize, batch_len: usize) {
    let expected = batch_len
        .checked_mul(n)
        .expect("batch frame count * PolarTree length overflows usize");
    assert_eq!(
        channels_len, expected,
        "channels length {channels_len} does not match batch_len * N ({batch_len} * {n})"
    );
    assert_eq!(
        out_u_len, expected,
        "out_u length {out_u_len} does not match batch_len * N ({batch_len} * {n})"
    );
}

/// Decode a packed batch of frames sequentially using a single reusable `workspace`.
///
/// Validates `workspace` and all slice dimensions before decoding any frame.
/// Each frame is transactional: on [`Error::EmptySupport`], that frame's output slice
/// in `out_u` is left untouched and its slot in `results` records the error.
///
/// # Panics
///
/// Panics if `workspace` is incompatible with `decoder`, or if `channels.len()` or `out_u.len()`
/// does not equal `results.len() * decoder.tree().len()`.
#[track_caller]
pub fn decode_batch_into<L: Llr>(
    decoder: &SclDecoder<'_>,
    channels: &[L],
    workspace: &mut SclWorkspace<L>,
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
) {
    decoder.validate_workspace(workspace);
    let n = decoder.tree().len();
    validate_batch_slices(n, channels.len(), out_u.len(), results.len());

    for ((ch, out), res) in channels
        .chunks_exact(n)
        .zip(out_u.chunks_exact_mut(n))
        .zip(results.iter_mut())
    {
        *res = decoder.decode_into(ch, workspace, out);
    }
}

/// Decode a packed batch of frames in parallel across `rayon` worker threads.
///
/// Allocates one [`SclWorkspace`] lazily per worker thread. Validates slice lengths and
/// decoder/LLR configuration upfront before dispatching work. Each frame is transactional:
/// on [`Error::EmptySupport`], that frame's output slice in `out_u` is left untouched and
/// its slot in `results` records the error.
///
/// # Errors
///
/// Returns [`Error::UnsupportedRule`], [`Error::GeometryOverflow`], or [`Error::ReserveFailed`]
/// if per-worker workspace initialization fails.
///
/// # Panics
///
/// Panics if `channels.len()` or `out_u.len()` does not equal `results.len() * decoder.tree().len()`.
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
#[track_caller]
pub fn decode_batch_par_into<L: Llr + Sync>(
    decoder: &SclDecoder<'_>,
    channels: &[L],
    out_u: &mut [u8],
    results: &mut [Result<DecodeReport, Error>],
) -> Result<(), Error> {
    let n = decoder.tree().len();
    validate_batch_slices(n, channels.len(), out_u.len(), results.len());
    decoder.check_workspace_config::<L>()?;

    if results.is_empty() {
        return Ok(());
    }

    channels
        .par_chunks_exact(n)
        .zip(out_u.par_chunks_exact_mut(n))
        .zip(results.par_iter_mut())
        .try_for_each_init(
            || decoder.workspace::<L>(),
            |ws_res, ((ch, out), res)| match ws_res {
                Ok(ws) => {
                    *res = decoder.decode_into(ch, ws, out);
                    Ok(())
                }
                Err(err) => Err(err.clone()),
            },
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{FrozenSpec, PolarTree};
    use crate::{Rule, Traversal};
    #[cfg(feature = "parallel")]
    use alloc::vec;

    #[test]
    fn sequential_batch_is_per_frame_transactional() {
        let tree = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ])
        .unwrap();
        let dec = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<f32>().unwrap();

        let empty_ch: [f32; 0] = [];
        let mut empty_out: [u8; 0] = [];
        let mut empty_res: [Result<DecodeReport, Error>; 0] = [];
        decode_batch_into(&dec, &empty_ch, &mut ws, &mut empty_out, &mut empty_res);

        let channels = [
            // frame 0: valid
            2.0f32,
            3.0,
            -4.0,
            5.0,
            // frame 1: odd parity violates FrozenZero
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            // frame 2: valid
            1.0,
            -2.0,
            3.0,
            -4.0,
        ];
        let mut out_u = [0xAAu8; 12];
        let mut results = [
            Err(Error::UnsupportedRule),
            Err(Error::UnsupportedRule),
            Err(Error::UnsupportedRule),
        ];
        decode_batch_into(&dec, &channels, &mut ws, &mut out_u, &mut results);

        assert!(results[0].is_ok());
        assert_eq!(results[1], Err(Error::EmptySupport { bit: 0 }));
        assert_eq!(&out_u[4..8], &[0xAAu8; 4]);
        assert!(results[2].is_ok());

        let mut single_u = [0u8; 4];
        let single_res = dec.decode_into(&channels[8..12], &mut ws, &mut single_u);
        assert_eq!(results[2], single_res);
        assert_eq!(&out_u[8..12], &single_u);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_batch_matches_sequential() {
        let tree = PolarTree::new(&[
            FrozenSpec::FrozenZero,
            FrozenSpec::Free,
            FrozenSpec::Free,
            FrozenSpec::Free,
        ])
        .unwrap();
        let dec_exact = SclDecoder::new(&tree, 4, Rule::Exact, Traversal::Canonical).unwrap();
        let mut out_empty = [0u8; 0];
        let mut res_empty: [Result<DecodeReport, Error>; 0] = [];
        assert_eq!(
            decode_batch_par_into(&dec_exact, &[0i8; 0], &mut out_empty, &mut res_empty),
            Err(Error::UnsupportedRule)
        );

        let dec = SclDecoder::new(&tree, 4, Rule::MinSum, Traversal::Fast).unwrap();
        let mut ws = dec.workspace::<i8>().unwrap();
        let mut channels = vec![0i8; 4 * 16];
        for (i, c) in channels.iter_mut().enumerate() {
            let sign = if i % 5 == 0 { -1i8 } else { 1i8 };
            *c = sign * i8::try_from((i % 9) + 1).unwrap();
        }
        let mut out_seq = vec![0u8; 4 * 16];
        let mut out_par = vec![0u8; 4 * 16];
        let mut res_seq = vec![Err(Error::UnsupportedRule); 16];
        let mut res_par = vec![Err(Error::UnsupportedRule); 16];

        decode_batch_into(&dec, &channels, &mut ws, &mut out_seq, &mut res_seq);
        decode_batch_par_into(&dec, &channels, &mut out_par, &mut res_par).unwrap();
        assert_eq!(out_seq, out_par);
        assert_eq!(res_seq, res_par);
    }
}
