"""Recover original 300 Hz DMER EEG for an existing 30 Hz GLHMM.

Reads the original datas.mat and existing preprocessed NPZ metadata. Does not
recompute features, train the model, or overwrite its input file. The timing
mapping follows the nominal time grid and end-alignment in the source script.
"""
from pathlib import Path
import numpy as np
import scipy.io as sio

# ------------------------- USER SETTINGS -------------------------
# DATA_ROOT = Path(r"C:\Users\pipo\Datasets-Docs\Multimodal Dataset for Mixed Emotion Recognition")
DATA_ROOT = Path(r"E:\MED_dataset")
FEATURE_NAME = "DMER_GLHMM_EEG_Hilbert_PPG_30Hz.npz"
SAVE_NAME = "DMER_GLHMM_Original_EEG_300Hz.npz"
FS_EEG = 300
FS_PPG = 100
FS_TARGET = 30
N_EEG_CHANNELS = 18
N_TRIALS = 32


def process_subject(feature_file, aligned_root):
    subject_id = feature_file.parent.name.removeprefix("subject_")
    mat_path = aligned_root / subject_id / "datas.mat"
    if not mat_path.is_file():
        raise FileNotFoundError(mat_path)
    # Read only the two arrays required by the original alignment procedure.
    data = sio.loadmat(mat_path, variable_names=["eeg_datas", "ppg_datas"])
    eeg, ppg = data["eeg_datas"], data["ppg_datas"]
    with np.load(feature_file, allow_pickle=False) as f:
        indices = np.asarray(f["indices"], dtype=np.int64)
        times = np.asarray(f["sample_times_s"], dtype=float).ravel()
        video_ids = np.asarray(f["video_ids"]).ravel()
        fs_target = float(np.asarray(f["sampling_rate_hz"]).item())
        trim_s = float(np.asarray(f["edge_trim_seconds"]).item())
        y_shape = f["Y"].shape
        n_features = y_shape[0]
        assert y_shape[1] == N_EEG_CHANNELS
    if fs_target != FS_TARGET:
        raise ValueError(f"{subject_id}: expected {FS_TARGET} Hz, got {fs_target}")
    if not np.isfinite(trim_s) or trim_s < 0:
        raise ValueError(f"{subject_id}: invalid edge trim")
    assert indices.shape == (N_TRIALS, 2)
    assert indices[0, 0] == 0 and indices[-1, 1] == n_features
    assert np.all(indices[:, 1] > indices[:, 0])
    assert np.array_equal(indices[1:, 0], indices[:-1, 1])
    assert len(times) == len(video_ids) == n_features
    ratio = FS_EEG // FS_TARGET
    trim_target = int(round(trim_s * FS_TARGET))
    trim_raw = trim_target * ratio
    raw_trials, raw_bounds, aligned_bounds, analysis_bounds = [], [], [], []
    gamma_to_raw = []
    raw_offset = 0
    for vid, (a, b) in enumerate(indices):
        # Same video selection and end alignment as the training script.
        eeg_trial = eeg[:N_EEG_CHANNELS, eeg[-2, :] == vid].T
        ppg_trial = ppg[0, ppg[-2, :] == vid]
        assert eeg_trial.shape[1] == N_EEG_CHANNELS
        if not np.isfinite(eeg_trial).all():
            raise ValueError(f"{subject_id} video {vid}: non-finite EEG")
        n_common = min(len(eeg_trial) // (FS_EEG // FS_PPG), len(ppg_trial))
        n_aligned = n_common * (FS_EEG // FS_PPG)
        if n_aligned <= 2 * trim_raw:
            raise ValueError(f"{subject_id} video {vid}: recording too short")
        aligned_start = len(eeg_trial) - n_aligned
        t = times[a:b]
        assert np.all(video_ids[a:b] == vid), (subject_id, vid, "video order mismatch")
        # The saved 30 Hz grid is relative to the aligned trial's beginning.
        expected_t = (trim_target + np.arange(b-a)) / FS_TARGET
        if not np.allclose(t, expected_t, rtol=0, atol=1e-7):
            raise ValueError(f"{subject_id} video {vid}: unexpected saved timeline")
        local_samples = np.rint(t * FS_EEG).astype(np.int64)
        # Do not assume all trials contain an integer number of 30 Hz bins.
        # Check that the saved grid matches the aligned duration up to one bin.
        usable_end = n_aligned - trim_raw
        n_target = (b - a) + 2 * trim_target
        allowed_lengths = {n_aligned // ratio, (n_aligned + ratio - 1) // ratio}
        if (n_target not in allowed_lengths or local_samples[0] != trim_raw
                or local_samples[-1] >= usable_end):
            raise ValueError(f"{subject_id} video {vid}: raw/feature duration mismatch")
        assert np.all(np.diff(local_samples) == ratio)
        mapped = raw_offset + aligned_start + local_samples
        # Half-open raw analysis interval; cap last bin at the true trimmed end.
        analysis_start = raw_offset + aligned_start + trim_raw
        analysis_end = raw_offset + aligned_start + min(usable_end, local_samples[-1] + ratio)
        raw_trials.append(eeg_trial)  # no filter, Hilbert, resample, or scaling
        raw_bounds.append((raw_offset, raw_offset + len(eeg_trial)))
        aligned_bounds.append((raw_offset + aligned_start, raw_offset + len(eeg_trial)))
        analysis_bounds.append((analysis_start, analysis_end))
        gamma_to_raw.append(mapped)
        raw_offset += len(eeg_trial)
        print(f"  Video {vid:02d}: raw={len(eeg_trial)}, aligned={n_aligned}, Gamma={b-a}")
    EEG_raw = np.concatenate(raw_trials, axis=0)
    gamma_to_eeg_raw = np.concatenate(gamma_to_raw)
    assert len(gamma_to_eeg_raw) == n_features
    assert np.all(np.diff(gamma_to_eeg_raw) > 0)
    output_file = feature_file.with_name(SAVE_NAME)
    np.savez_compressed(
        output_file,
        EEG_raw=EEG_raw,
        indices_raw=np.asarray(raw_bounds, dtype=np.int64),
        indices_raw_aligned=np.asarray(aligned_bounds, dtype=np.int64),
        indices_raw_analysis=np.asarray(analysis_bounds, dtype=np.int64),
        indices=indices,
        gamma_to_eeg_raw=gamma_to_eeg_raw,
        sample_times_s=times,
        video_ids=video_ids,
        trial_video_ids=np.arange(N_TRIALS),
        subject_id=np.array(subject_id),
        fs_eeg=FS_EEG,
        fs_gamma=FS_TARGET,
        edge_trim_seconds=trim_s,
        channel_indices=np.arange(N_EEG_CHANNELS),
    )
    print(f"Saved {output_file} | EEG_raw {EEG_raw.shape}")
    return output_file


def main():
    # Match the exact feature-file ordering used for group training.
    feature_files = sorted((DATA_ROOT / "preprocessed_GLHMM").glob(f"*/{FEATURE_NAME}"))
    if not feature_files:
        raise FileNotFoundError("No existing GLHMM feature files found; check DATA_ROOT")
    print("Subjects found:", len(feature_files))
    for feature_file in feature_files:
        print("Processing", feature_file.parent.name)
        process_subject(feature_file, DATA_ROOT / "Aligned_data_001")
    print("Original EEG extraction complete.")


if __name__ == "__main__":
    main()
