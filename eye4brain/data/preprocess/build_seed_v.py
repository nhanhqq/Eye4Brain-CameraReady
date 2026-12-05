"""Build the canonical contiguous SEED-V .npz cache from official BCMI files.

SEED-V provides paired 62-channel x 5-band EEG differential entropy (310 features) and
33 eye-movement features across 16 subjects, 3 sessions, and 45 trials per subject.
Classes: 0 = Disgust, 1 = Fear, 2 = Sad, 3 = Neutral, 4 = Happy.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
from pathlib import Path

import numpy as np

from .build_seed_iv import consecutive_sequences

CLASS_NAMES = ["Disgust", "Fear", "Sad", "Neutral", "Happy"]
EYE_GROUPS = {
    "pupil": list(range(0, 12)),
    "gaze": list(range(12, 16)),
    "fixation": [20, 21],
    "saccade": list(range(16, 20)),
    "blink": list(range(22, 33)),
}


class _SafeNumpyUnpickler(pickle.Unpickler):
    """Restricted unpickler permitting only NumPy array reconstruction."""

    _ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy._core.numeric", "_frombuffer"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"Disallowed pickle class: {module}.{name}")
        return super().find_class(module, name)


def _read_seed_v_npz(path: Path) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    with np.load(path, allow_pickle=False) as packed:
        data = _SafeNumpyUnpickler(io.BytesIO(packed["data"].tobytes())).load()
        label = _SafeNumpyUnpickler(io.BytesIO(packed["label"].tobytes())).load()
    return data, label


def build_seed_v(root: str | Path, out: str | Path, time_steps: int = 8) -> None:
    root = Path(root)
    out = Path(out)
    names = ("pupil", "gaze", "fixation", "saccade", "blink")
    fields: dict[str, list] = {
        k: []
        for k in ("eeg_de", "label", "subject", "session", "trial", "window_indices", "eye_mask", *(f"eye_{n}" for n in names))
    }

    for subject in range(1, 17):
        eeg_path = root / "EEG_DE_features" / f"{subject}_123.npz"
        eye_path = root / "Eye_movement_features" / f"{subject}_123.npz"
        eeg_dict, eeg_labels = _read_seed_v_npz(eeg_path)
        eye_dict, eye_labels = _read_seed_v_npz(eye_path)

        for trial in range(45):
            de = np.asarray(eeg_dict[trial], dtype=np.float32).reshape(-1, 62, 5)
            em = np.asarray(eye_dict[trial], dtype=np.float32)
            yl = np.unique(np.asarray(eeg_labels[trial]))
            yo = np.unique(np.asarray(eye_labels[trial]))
            if len(yl) != 1 or not np.array_equal(yl, yo):
                raise ValueError(f"Label mismatch for subject {subject}, trial {trial}")

            length = min(len(de), len(em))
            sequences = consecutive_sequences(length, time_steps)
            label = int(yl[0])
            session = trial // 15 + 1
            trial_id = trial + 1

            for seg in sequences:
                fields["eeg_de"].append(de[seg])
                parts = [em[seg][:, EYE_GROUPS[n]] for n in names]
                for name, part in zip(names, parts):
                    fields[f"eye_{name}"].append(part)
                fields["eye_mask"].append(np.stack([np.isfinite(p).all(-1) for p in parts], axis=-1))
                fields["label"].append(label)
                fields["subject"].append(subject)
                fields["session"].append(session)
                fields["trial"].append(trial_id)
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
            ),
        )
        for k, v in fields.items()
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    manifest = {
        "dataset": "seedv",
        "class_names": CLASS_NAMES,
        "time_steps": time_steps,
        "samples": int(len(arrays["label"])),
        "eye_group_indices": EYE_GROUPS,
    }
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved SEED-V cache to {out} ({manifest['samples']} sequences).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical SEED-V feature cache.")
    parser.add_argument("--root", required=True, help="Path to extracted SEED-V directory")
    parser.add_argument("--out", default="data/cache/seedv_de_eye_t8.npz", help="Output .npz path")
    parser.add_argument("--time-steps", type=int, default=8)
    args = parser.parse_args()
    build_seed_v(args.root, args.out, args.time_steps)


if __name__ == "__main__":
    main()
