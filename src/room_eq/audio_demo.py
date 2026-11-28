"""Before/after listening examples rendered from measured room responses.

A dry test signal is synthesized here (a bass line with harmonics and a
kick drum, so there are no licensing questions), filtered by the fitted
mean EQ, and convolved with measured MeshRIR responses. EQ before the room
is equivalent to EQ after it for these linear time-invariant systems.

Seats: the center training position (the level anchor), the worst training
seat after EQ, the median held-out seat and the worst held-out seat. Each
corrected clip is matched in RMS level to its uncorrected clip so loudness
does not bias the comparison, and one common gain keeps every file below
the configured peak. The audio is a presentation aid; the response metrics
remain the evidence.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, sosfilt

from room_eq.biquad import peaking_sos, response_db
from room_eq.common import Plane, fit_best, load_configs, make_objective, standard_starts, write_json
from room_eq.data import ARCHIVE, SAMPLE_RATE
from room_eq.experiments import spatial_splits


def synthesize(duration, sample_rate, seed):
    """Deterministic bass-and-kick loop concentrated below about 1 kHz."""
    rng = np.random.default_rng(seed)
    time = np.arange(int(duration * sample_rate)) / sample_rate
    signal = np.zeros_like(time)
    notes = [55.0, 65.41, 73.42, 82.41, 98.0, 82.41, 73.42, 65.41]
    note_length = duration / len(notes)
    for index, frequency in enumerate(notes):
        start = index * note_length
        local = time - start
        active = (local >= 0) & (local < note_length)
        envelope = np.where(active, np.minimum(local / 0.01, 1) * np.exp(-local / 0.45), 0)
        for harmonic in range(1, 7):
            signal += envelope * np.sin(2 * np.pi * frequency * harmonic * time) / harmonic**1.2
    beat = note_length / 2
    for start in np.arange(0, duration, beat):
        local = time - start
        active = local >= 0
        sweep = 45 + 105 * np.exp(-local / 0.03)
        phase = 2 * np.pi * np.cumsum(np.where(active, sweep, 0)) / sample_rate
        signal += 1.6 * np.where(active, np.exp(-local / 0.12) * np.sin(phase), 0)
    noise = rng.normal(size=time.size)
    signal += 0.02 * np.convolve(noise, np.ones(8) / 8, mode="same")
    return signal / np.max(np.abs(signal))


def rms(signal):
    return float(np.sqrt(np.mean(signal**2)))


def run(archive, output, config_path):
    config, extended = load_configs(config_path)
    settings = extended["audio"]
    plane = Plane(archive, config)
    split_config = {**config, "spatial_seeds": [settings["seed"]], "training_counts": [settings["train_count"]]}
    _, train, test = next(spatial_splits(plane.receivers, split_config, settings["orientation"]))
    reference = float(plane.spectra[int(train[0])].mean())
    train_db, test_db = plane.stack(train) - reference, plane.stack(test) - reference
    best = fit_best(make_objective(train_db, plane.frequencies, config, 1.0),
                    standard_starts(config, config["spatial_starts"]), config)
    eq = response_db(best["parameters"], plane.frequencies, SAMPLE_RATE)
    train_after = np.sqrt(np.mean((train_db + eq) ** 2, axis=1))
    test_after = np.sqrt(np.mean((test_db + eq) ** 2, axis=1))
    order = np.argsort(test_after)
    seats = {
        "center_training": (int(train[0]), "train"),
        "worst_training": (int(train[np.argmax(train_after)]), "train"),
        "median_heldout": (int(test[order[len(order) // 2]]), "test"),
        "worst_heldout": (int(test[order[-1]]), "test"),
    }
    dry = synthesize(settings["duration_s"], SAMPLE_RATE, settings["synthesis_seed"])
    equalized = sosfilt(peaking_sos(best["parameters"], SAMPLE_RATE), dry)
    impulses = plane.dataset.load([seat for seat, _ in seats.values()])
    clips = {"dry": dry}
    details = {}
    for (name, (seat, split)), impulse in zip(seats.items(), impulses):
        before = fftconvolve(dry, impulse)[: dry.size + SAMPLE_RATE // 2]
        after = fftconvolve(equalized, impulse)[: before.size]
        after *= rms(before) / rms(after)
        clips[f"{name}_no_eq"], clips[f"{name}_mean_eq"] = before, after
        db = plane.spectra[seat] - reference
        details[name] = {
            "receiver_id": seat, "split": split, "xyz_m": plane.receivers[seat].tolist(),
            "rmse_no_eq_db": float(np.sqrt(np.mean(db**2))),
            "rmse_mean_eq_db": float(np.sqrt(np.mean((db + eq) ** 2))),
        }
    clips["dry"] = dry * rms(clips["center_training_no_eq"]) / rms(dry)
    gain = settings["peak"] / max(np.max(np.abs(clip)) for clip in clips.values())
    output.mkdir(parents=True, exist_ok=True)
    for name, clip in clips.items():
        wavfile.write(output / f"{name}.wav", SAMPLE_RATE, np.round(clip * gain * 32767).astype(np.int16))
    write_json(output / "manifest.json", {
        **plane.provenance(archive), "orientation": settings["orientation"], "seed": settings["seed"],
        "train_ids": train, "test_ids": test, "level_reference_db": reference,
        "filters": [{"gain_db": g, "frequency_hz": float(np.exp(f)), "q": float(np.exp(q))}
                    for g, f, q in np.asarray(best["parameters"]).reshape(-1, 3)],
        "seats": details, "common_gain": gain, "peak": settings["peak"],
        "level_matching": "each EQ clip scaled to the RMS of the same seat without EQ",
        "files": sorted(f"{name}.wav" for name in clips),
    })
    plot(output, plane, seats, reference, eq)
    print(f"Saved {len(clips)} WAV files to {output}")


def plot(output, plane, seats, reference, eq):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True, layout="constrained")
    for ax, (name, (seat, split)) in zip(axes, seats.items()):
        db = plane.spectra[seat] - reference
        ax.semilogx(plane.frequencies, db, color="0.55", label="No EQ")
        ax.semilogx(plane.frequencies, db + eq, color="#17405c", label="Mean EQ")
        ax.axhline(0, color="0.35", linestyle="--", linewidth=1)
        ax.set(title=f"{name.replace('_', ' ')} (#{seat})", xlabel="Frequency (Hz)")
    axes[0].set_ylabel("Response re target (dB)")
    axes[0].legend()
    figure.savefig(output / "audio_seats.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--config", type=Path, default=Path("configs/extended.yaml"))
    parser.add_argument("--output", type=Path, default=Path("results/audio"))
    args = parser.parse_args()
    run(args.archive, args.output, args.config)


if __name__ == "__main__":
    main()
