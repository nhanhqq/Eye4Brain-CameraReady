"""Build the canonical contiguous SEED-IV .npz cache from official BCMI files.

Official SEED-IV eye feature groups (31 features):
  - pupil:       columns 0..11  (12 features)
  - gaze:        columns 12..15 (4 features)
  - fixation:    columns 16..17 (2 features)
  - saccade:     columns 18..21 (4 features)
  - blink/event: columns 22..30 (9 features)

Classes: 0 = Neutral, 1 = Sad, 2 = Fear, 3 = Happy (15 subjects, 3 sessions, 24 trials/session).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, stft

from eye4brain.models.eeg_encoder import DEFAULT_REGIONS

SESSION_LABELS: tuple[tuple[int, ...], ...] = (
    (1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3),
    (2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1),
    (1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0),
)
CLASS_NAMES = ["Neutral", "Sad", "Fear", "Happy"]
FREQ_BANDS = ((1, 4), (4, 8), (8, 14), (14, 31), (31, 50))


def consecutive_sequences(windows: int, time_steps: int = 8, stride: int | None = None) -> np.ndarray:
    """Slice a trial into contiguous T-window sequences without crossing trial boundaries."""
    stride = time_steps if stride is None else stride
    if not (1 <= stride <= time_steps):
        raise ValueError("Require 1 <= stride <= time_steps.")
    if windows < time_steps:
        raise ValueError(f"Trial has only {windows} windows; needs at least {time_steps}.")
    starts = list(range(0, windows - time_steps + 1, stride))
    if starts[-1] != windows - time_steps:
        starts.append(windows - time_steps)
    return np.asarray(starts)[:, None] + np.arange(time_steps)[None, :]


def _compute_spec_and_conn(raw_window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute regional STFT log-power spectrograms and 5-band Pearson connectivity matrices."""
    regional = np.stack([raw_window[list(ids)].mean(axis=0) for ids in DEFAULT_REGIONS])
    specs = []
    for sig in regional:
        _, _, z = stft(sig, fs=200, nperseg=64, noverlap=48, boundary=None, padded=False)
        specs.append(np.log1p(np.abs(z) ** 2).astype(np.float32))
    conn = []
    for low, high in FREQ_BANDS:
        sos = butter(3, (low, high), btype="bandpass", fs=200, output="sos")
        filtered = sosfiltfilt(sos, regional, axis=-1)
        conn.append(np.nan_to_num(np.corrcoef(filtered), nan=0.0).astype(np.float32))
    return np.stack(specs), np.stack(conn)


def build_seed_iv(root: str | Path, out: str | Path, time_steps: int = 8, stride: int | None = None) -> None:
    root = Path(root)
    out = Path(out)
    eeg_root = root / "eeg_feature_smooth"
    eye_root = root / "eye_feature_smooth"
    raw_root = root / "eeg_raw_data"

    fields: dict[str, list] = {
        k: []
        for k in (
            "eeg_de",
            "eeg_spec",
            "eeg_conn",
            "eye_pupil",
            "eye_gaze",
            "eye_fixation",
            "eye_saccade",
            "eye_blink",
            "eye_mask",
            "label",
            "subject",
            "session",
            "trial",
            "window_indices",
        )
    }
    skipped = []

    for session in (1, 2, 3):
        for eeg_path in sorted((eeg_root / str(session)).glob("*.mat")):
            eye_path = eye_root / str(session) / eeg_path.name
            raw_path = raw_root / str(session) / eeg_path.name
            if not eye_path.exists() or not raw_path.exists():
                raise FileNotFoundError(f"Missing paired eye/raw file for {eeg_path}")
            try:
                eeg, eye, raw = loadmat(eeg_path), loadmat(eye_path), loadmat(raw_path)
            except Exception as exc:
                skipped.append({"path": str(raw_path), "reason": str(exc)})
                continue

            match = re.match(r"(\d+)_", eeg_path.name)
            if not match:
                raise ValueError(f"Cannot parse subject ID from {eeg_path.name}")
            subject = int(match.group(1))

            for trial in range(1, 25):
                de = np.asarray(eeg[f"de_LDS{trial}"]).transpose(1, 0, 2).astype(np.float32)
                eye_trial = np.asarray(eye[f"eye_{trial}"]).transpose(1, 0).astype(np.float32)
                raw_key = next(k for k in raw if k.endswith(f"eeg{trial}"))
                raw_trial = np.asarray(raw[raw_key], dtype=np.float32)
                if de.shape[0] != eye_trial.shape[0]:
                    raise ValueError(f"EEG/eye length mismatch in {eeg_path} trial {trial}")

                sequences = consecutive_sequences(len(de), time_steps, stride)
                views = {
                    int(i): _compute_spec_and_conn(raw_trial[:, i * 800 : (i + 1) * 800])
                    for i in np.unique(sequences)
                }
                for seg in sequences:
                    fields["eeg_de"].append(de[seg].astype(np.float16))
                    fields["eeg_spec"].append(np.stack([views[int(i)][0] for i in seg]).astype(np.float16))
                    fields["eeg_conn"].append(np.stack([views[int(i)][1] for i in seg]).astype(np.float16))
                    sel_eye = eye_trial[seg]
                    groups = (sel_eye[:, :12], sel_eye[:, 12:16], sel_eye[:, 16:18], sel_eye[:, 18:22], sel_eye[:, 22:31])
                    for name, grp in zip(("pupil", "gaze", "fixation", "saccade", "blink"), groups):
                        fields[f"eye_{name}"].append(grp)
                    fields["eye_mask"].append(np.stack([np.isfinite(g).all(-1) for g in groups], axis=-1))
                    fields["label"].append(SESSION_LABELS[session - 1][trial - 1])
                    fields["subject"].append(subject)
                    fields["session"].append(session)
                    fields["trial"].append(trial)
                    fields["window_indices"].append(seg)

    arrays = {
        k: np.asarray(
            v,
            dtype=(
                np.int64
                if k in ("label", "subject", "session", "trial", "window_indices")
                else np.uint8
                if k == "eye_mask"
                else np.float32
                if k.startswith("eye_")
                else np.float16
            ),
        )
        for k, v in fields.items()
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    manifest = {
        "dataset": "seediv",
        "class_names": CLASS_NAMES,
        "time_steps": time_steps,
        "stride": stride or time_steps,
        "samples": int(len(arrays["label"])),
        "skipped_corrupt_sources": skipped,
    }
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved SEED-IV cache to {out} ({manifest['samples']} sequences).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical SEED-IV feature cache.")
    parser.add_argument("--root", required=True, help="Path to extracted SEED-IV directory")
    parser.add_argument("--out", default="data/cache/seediv_contiguous_t8.npz", help="Output .npz path")
    parser.add_argument("--time-steps", type=int, default=8)
    parser.add_argument("--stride", type=int, default=None)
    args = parser.parse_args()
    build_seed_iv(args.root, args.out, args.time_steps, args.stride)


if __name__ == "__main__":
    main()
