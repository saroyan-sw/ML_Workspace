"""
Generate a synthetic Hilbert-stage dataset that mimics the uploaded data:
  - complex Gaussian noise
  - a range-dependent noise floor (bright band, like image 1)
  - a zero-Doppler CLUTTER ridge at a few range bins (like image 3 top)
  - a faint MOVING TARGET: a short range extent, coherent linear phase ramp
    (non-zero Doppler) spread across many impulses (like image 4/5)

Saves amplitude.npy and phase.npy (shape = [range, time]) plus a truth mask.
Small by default so it loads instantly; pass --big for a stress test.
"""
import argparse
import numpy as np


def make(n_range=512, n_time=2048, seed=0, target_snr_db=-3.0):
    rng = np.random.default_rng(seed)

    # complex Gaussian noise
    z = (rng.standard_normal((n_range, n_time))
         + 1j * rng.standard_normal((n_range, n_time))) / np.sqrt(2)

    # range-dependent floor: stronger noise near the bottom range bins
    floor = 1.0 + 2.5 * np.linspace(0, 1, n_range)[:, None] ** 3
    z *= floor

    # zero-Doppler clutter ridge (constant phase across time) at some bins
    clutter_bins = [n_range // 6, n_range // 6 + 3]
    for b in clutter_bins:
        z[b] += 3.0 * np.exp(1j * rng.uniform(0, 2 * np.pi))

    # ---- moving target -----------------------------------------------------
    tgt_range = slice(n_range // 3, n_range // 3 + 4)   # a few range bins
    tgt_time = slice(int(0.15 * n_time), int(0.65 * n_time))  # a dwell
    t = np.arange(n_time)
    doppler = 0.6                    # rad / sample (clearly non-zero)
    ramp = np.exp(1j * doppler * t)  # coherent linear phase ramp
    amp_scale = 10 ** (target_snr_db / 20.0)
    target = np.zeros((n_range, n_time), dtype=complex)
    target[tgt_range, tgt_time] = amp_scale * ramp[tgt_time]
    z += target

    mask = np.zeros((n_range, n_time), dtype=np.uint8)
    mask[tgt_range, tgt_time] = 1

    amplitude = np.abs(z).astype(np.float32)
    phase = np.angle(z).astype(np.float32)
    return amplitude, phase, mask


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true",
                    help="4000 x 32000 stress-test size")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    if args.big:
        amp, ph, m = make(n_range=4000, n_time=32000)
    else:
        amp, ph, m = make()
    np.save(f"{args.out}/amplitude.npy", amp)
    np.save(f"{args.out}/phase.npy", ph)
    np.save(f"{args.out}/truth_mask.npy", m)
    print("saved amplitude.npy phase.npy truth_mask.npy  shape", amp.shape)
