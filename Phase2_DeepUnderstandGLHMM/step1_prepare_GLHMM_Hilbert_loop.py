"""Prepare the DMER EEG/PPG data for a GLHMM at 100 samples/second.

Y: 18 EEG 1--30 Hz Hilbert *amplitude* envelopes at 100 Hz.
X: PPG-derived instantaneous heart rate and pulse amplitude at 100 Hz.

Each video is processed independently, with the original 32-video ordering.
Time points are aligned using the ends of the pre-aligned recordings, as in
the original script. Check this assumption if your recording has timestamps.

Requirements: numpy, pandas, scipy, scikit-learn, neurokit2, glhmm.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.preprocessing import StandardScaler
import neurokit2 as nk
from glhmm import preproc


# ------------------------- USER SETTINGS -------------------------
DATA_ROOT = Path(
    r"C:\Users\pipo\Datasets-Docs\Multimodal Dataset for Mixed Emotion Recognition"
    # r"E:\MED_dataset"
)
ALIGNED_ROOT = DATA_ROOT / "Aligned_data_001"
BEHAVIOR_ROOT = DATA_ROOT / "behave_data"
SAVE_ROOT = DATA_ROOT / "preprocessed_GLHMM"
SAVE_NAME = "DMER_GLHMM_EEG_Hilbert_PPG_30Hz.npz"

FS_EEG = 300
FS_PPG = 100
FS_TARGET = 30  
EEG_BAND_HZ = (1, 30)
N_EEG_CHANNELS = 18
N_TRIALS = 32
SKIP_SUBJECTS = {"2", "35"}  # Subjects with missing data in the original script

MIN_HR_BPM = 40.0
MAX_HR_BPM = 180.0
EDGE_TRIM_SECONDS = 2.0  # Remove filter/Hilbert edges; set to 0 to retain all
PPG_GAP_WARNING_SECONDS = 4.0


def extract_ppg_features(ppg_raw, trial_name):
    """Return [heart_rate_BPM, pulse_amplitude] at *every* 100-Hz sample.

    HR = 60 / (time between adjacent valid systolic peaks).
    Pulse amplitude = current systolic peak - lowest cleaned PPG sample
    between the previous and current systolic peaks.

    Beat-level observations are linearly interpolated to 100 Hz, separately
    for every trial. Outside the first/last valid beat, np.interp holds the
    nearest estimate constant. No information at 100 Hz is implied by this.
    """
    ppg_raw = np.asarray(ppg_raw, dtype=float).ravel()
    if ppg_raw.size < 3 * FS_PPG or not np.isfinite(ppg_raw).all():
        raise ValueError(f"{trial_name}: PPG too short or contains NaN/Inf")

    clean = np.asarray(
        nk.ppg_clean(ppg_raw, sampling_rate=FS_PPG), dtype=float
    )
    if not np.isfinite(clean).all():
        raise ValueError(f"{trial_name}: cleaned PPG contains NaN/Inf")

    peak_info = nk.ppg_findpeaks(clean, sampling_rate=FS_PPG)
    peaks = np.asarray(peak_info["PPG_Peaks"], dtype=int)
    peaks = np.unique(peaks[(peaks >= 0) & (peaks < len(clean))])
    if len(peaks) < 3:
        raise ValueError(f"{trial_name}: fewer than 3 PPG peaks detected")

    # Associate each interbeat interval / pulse amplitude with its LATER peak.
    ibi_s = np.diff(peaks) / FS_PPG
    valid_ibi = (ibi_s >= 60.0 / MAX_HR_BPM) & (
        ibi_s <= 60.0 / MIN_HR_BPM
    )

    amplitudes = np.full(len(ibi_s), np.nan, dtype=float)
    for j in range(1, len(peaks)):
        previous_peak, current_peak = peaks[j - 1], peaks[j]
        # Exclude the previous peak itself when searching for the pulse foot.
        trough = np.min(clean[previous_peak + 1 : current_peak + 1])
        amplitudes[j - 1] = clean[current_peak] - trough

    valid_amplitude = valid_ibi & np.isfinite(amplitudes) & (amplitudes > 0)
    peak_times_s = peaks[1:] / FS_PPG

    if valid_ibi.sum() < 2 or valid_amplitude.sum() < 2:
        raise ValueError(
            f"{trial_name}: too few plausible PPG beats for heart rate or "
            "pulse amplitude. Check the waveform and peak detection."
        )

    hr_times = peak_times_s[valid_ibi]
    hr_values = 60.0 / ibi_s[valid_ibi]
    amplitude_times = peak_times_s[valid_amplitude]
    amplitude_values = amplitudes[valid_amplitude]

    max_gap_s = max(
        float(np.max(np.diff(hr_times))),
        float(np.max(np.diff(amplitude_times))),
    )
    if max_gap_s > PPG_GAP_WARNING_SECONDS:
        warnings.warn(
            f"{trial_name}: {max_gap_s:.1f}-second gap between valid beats; "
            "interpolated features may be unreliable during this interval.",
            stacklevel=2,
        )

    time_s = np.arange(len(clean), dtype=float) / FS_PPG
    heart_rate = np.interp(time_s, hr_times, hr_values)
    pulse_amplitude = np.interp(
        time_s, amplitude_times, amplitude_values
    )
    features = np.column_stack((heart_rate, pulse_amplitude))

    qc = {
        "detected_peaks": int(len(peaks)),
        "valid_ibi_fraction": float(np.mean(valid_ibi)),
        "max_valid_beat_gap_s": max_gap_s,
    }
    return features, qc


def preprocess_eeg(eeg_ch_by_time, trial_name):
    """Call GLHMM to band-pass, compute Hilbert amplitude, downsample to 100 Hz.

    IMPORTANT: glhmm's `onpower=True` computes abs(hilbert(...)), i.e. the
    amplitude envelope, NOT squared amplitude (power).

    Set standardise=False here to retain *between-video* amplitude differences;
    EEG features are z-scored across all 32 videos later, once per subject.
    """
    eeg_time_by_ch = np.array(eeg_ch_by_time.T, dtype=float, copy=True)
    if eeg_time_by_ch.shape[1] != N_EEG_CHANNELS:
        raise ValueError(f"{trial_name}: expected {N_EEG_CHANNELS} EEG channels")
    if not np.isfinite(eeg_time_by_ch).all():
        raise ValueError(f"{trial_name}: EEG contains NaN/Inf")

    indices = np.array([[0, len(eeg_time_by_ch)]], dtype=int)
    envelope, new_indices, _log = preproc.preprocess_data(
        data=eeg_time_by_ch,
        indices=indices,
        fs=FS_EEG,
        filter=EEG_BAND_HZ,
        onpower=True,
        downsample=FS_TARGET,
        standardise=False,
    )
    if envelope.shape[1] != N_EEG_CHANNELS:
        raise ValueError(f"{trial_name}: EEG channel count changed unexpectedly")
    if not np.array_equal(new_indices, [[0, len(envelope)]]):
        raise ValueError(f"{trial_name}: unexpected GLHMM trial indices")
    if not np.isfinite(envelope).all():
        raise ValueError(f"{trial_name}: EEG envelopes contain NaN/Inf")
    return envelope


def load_behavior(subject_id):
    """Preserve the original behavior-to-video mapping (video IDs 0..31)."""
    subject_folder = BEHAVIOR_ROOT / f"behave_GLHMM_subject_{subject_id}"
    behavioral_data = {
        "VAD": pd.read_csv(
            subject_folder / "Arousal_Valence.csv", header=None
        ).to_numpy(),
        "Emotion": pd.read_csv(
            subject_folder / "Emotions.csv", header=None
        ).to_numpy(),
        "PANAS": pd.read_csv(
            subject_folder / "Panas.csv", header=None
        ).to_numpy(),
    }
    return {
        name: [values[values[:, 0] == vid, 1:] for vid in range(N_TRIALS)]
        for name, values in behavioral_data.items()
    }


def process_subject(subject_id):
    print(f"################ Processing subject {subject_id}...")
    mat_path = ALIGNED_ROOT / subject_id / "datas.mat"
    data = sio.loadmat(mat_path)
    eeg, ppg = data["eeg_datas"], data["ppg_datas"]
    behavior = load_behavior(subject_id)

    eeg_envelopes_by_trial = []
    ppg_features_by_trial = []
    trial_lengths = []
    trial_ids = []
    trial_times = []
    ppg_qc = []

    for vid in range(N_TRIALS):
        trial_name = f"subject {subject_id}, video {vid}"
        eeg_trial = eeg[:N_EEG_CHANNELS, eeg[-2, :] == vid]
        ppg_trial = ppg[0, ppg[-2, :] == vid]

        # n_common = min(eeg_trial.shape[1] // 3, ppg_trial.shape[0])
        # trim = int(round(EDGE_TRIM_SECONDS * FS_TARGET))
        # if n_common <= 2 * trim + 3 * FS_TARGET:
        #     raise ValueError(f"{trial_name}: insufficient common recording")

        # eeg_aligned = eeg_trial[:, -n_common * 3 :]
        # ppg_aligned = ppg_trial[-n_common:]

        # eeg_envelope = preprocess_eeg(eeg_aligned, trial_name)
        # ppg_features, qc = extract_ppg_features(ppg_aligned, trial_name)

        # if len(eeg_envelope) != n_common or len(ppg_features) != n_common:
        #     raise ValueError(
        #         f"{trial_name}: EEG and PPG lengths disagree after processing: "
        #         f"{len(eeg_envelope)} vs {len(ppg_features)} (expected {n_common})"
        #     )

        # if trim:
        #     eeg_envelope = eeg_envelope[trim:-trim]
        #     ppg_features = ppg_features[trim:-trim]
        # times_s = np.arange(trim, n_common - trim) / FS_TARGET
        
        
        # =========================
        # ALIGN ORIGINAL RECORDINGS
        # =========================

        n_common = min(
            eeg_trial.shape[1] // 3,
            ppg_trial.shape[0]
        )

        eeg_aligned = eeg_trial[:, -n_common * 3:]
        ppg_aligned = ppg_trial[-n_common:]

        # =========================
        # EEG HILBERT ENVELOPE
        # =========================

        # 300 Hz -> FS_TARGET
        eeg_envelope = preprocess_eeg(
            eeg_aligned, trial_name
        )

        # =========================
        # PPG FEATURE EXTRACTION
        # =========================

        # Extract HR and pulse amplitude at original 100 Hz
        ppg_features_100hz, qc = extract_ppg_features(
            ppg_aligned, trial_name
        )

        # =========================
        # COMMON TARGET TIMELINE
        # =========================

        n_target = len(eeg_envelope)

        times_ppg = np.arange(
            len(ppg_features_100hz)
        ) / FS_PPG

        times_target = np.arange(
            n_target
        ) / FS_TARGET

        # Interpolate PPG features onto the EEG timeline
        ppg_features = np.column_stack([
            np.interp(
                times_target,
                times_ppg,
                ppg_features_100hz[:, col]
            )
            for col in range(ppg_features_100hz.shape[1])
        ])

        # =========================
        # REMOVE EDGE ARTIFACTS
        # =========================

        trim = int(round(EDGE_TRIM_SECONDS * FS_TARGET))

        if n_target <= 2 * trim + 3 * FS_TARGET:
            raise ValueError(
                f"{trial_name}: insufficient common recording"
            )

        if trim:
            eeg_envelope = eeg_envelope[trim:-trim]
            ppg_features = ppg_features[trim:-trim]
            times_target = times_target[trim:-trim]

        times_s = times_target

        # Validate alignment
        assert len(eeg_envelope) == len(ppg_features)
        assert len(eeg_envelope) == len(times_s)


        eeg_envelopes_by_trial.append(eeg_envelope)
        ppg_features_by_trial.append(ppg_features)
        trial_lengths.append(len(eeg_envelope))
        trial_ids.append(np.full(len(eeg_envelope), vid, dtype=int))
        trial_times.append(times_s)
        ppg_qc.append(qc)

        print(
            f"  Video {vid:02d}: {len(eeg_envelope)} samples, "
            f"PPG beats={qc['detected_peaks']}, "
            f"valid IBIs={qc['valid_ibi_fraction']:.0%}"
        )

    # GLHMM conventions: Y = brain data, X = physiology regressors.
    Y_raw = np.concatenate(eeg_envelopes_by_trial, axis=0)  # T x 18
    X_raw = np.concatenate(ppg_features_by_trial, axis=0)  # T x 2

    # Standardise once ACROSS TRIALS for this subject; GLHMM's per-trial
    # standardisation would discard potentially meaningful trial amplitude.
    scaler_eeg = StandardScaler()
    scaler_ppg = StandardScaler()
    Y_std = scaler_eeg.fit_transform(Y_raw)
    X_std = scaler_ppg.fit_transform(X_raw)
    if not (np.isfinite(Y_std).all() and np.isfinite(X_std).all()):
        raise ValueError(f"subject {subject_id}: non-finite standardized data")
    if np.any(np.std(Y_raw, axis=0) == 0) or np.any(
        np.std(X_raw, axis=0) == 0
    ):
        raise ValueError(f"subject {subject_id}: a feature is constant across trials")

    ends = np.cumsum(trial_lengths)
    starts = np.concatenate(([0], ends[:-1]))
    indices = np.column_stack((starts, ends))

    trial_labels = np.array([0] * 8 + [1] * 8 + [2] * 16, dtype=int)
    emotion_labels = np.repeat(trial_labels, trial_lengths)
    video_ids = np.concatenate(trial_ids)
    sample_times_s = np.concatenate(trial_times)

    assert len(X_std) == len(Y_std) == len(video_ids) == len(emotion_labels)
    assert len(indices) == N_TRIALS and indices[-1, 1] == len(Y_std)

    output_dir = SAVE_ROOT / f"subject_{subject_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / SAVE_NAME
    np.savez_compressed(
        output_file,
        # Preserve the original main output keys, now at 100 Hz.
        X=X_std,
        Y=Y_std,
        indices=indices,
        emotion_labels=emotion_labels,
        trial_labels=trial_labels,
        video_ids=video_ids,
        VAD=behavior["VAD"],
        Emotion=behavior["Emotion"],
        PANAS=behavior["PANAS"],
        
        # Extra reproducibility / quality-control metadata.
        X_feature_names=np.array(["heart_rate_bpm", "ppg_pulse_amplitude_au"]),
        Y_feature_names=np.array([f"eeg_envelope_ch{j+1}" for j in range(18)]),
        X_mean=scaler_ppg.mean_,
        X_scale=scaler_ppg.scale_,
        Y_mean=scaler_eeg.mean_,
        Y_scale=scaler_eeg.scale_,
        sample_times_s=sample_times_s,
        sampling_rate_hz=FS_TARGET,
        eeg_band_hz=np.array(EEG_BAND_HZ),
        edge_trim_seconds=EDGE_TRIM_SECONDS,
        ppg_detected_peaks=np.array([q["detected_peaks"] for q in ppg_qc]),
        ppg_valid_ibi_fraction=np.array(
            [q["valid_ibi_fraction"] for q in ppg_qc]
        ),
        ppg_max_valid_beat_gap_s=np.array(
            [q["max_valid_beat_gap_s"] for q in ppg_qc]
        ),
    )
    print(f"Saved: {output_file} | X {X_std.shape} | Y {Y_std.shape}")


def main():
    if FS_EEG != 300 or FS_PPG != 100:
        raise ValueError("Original EEG must be 300 Hz and PPG must be 100 Hz")
    if not 0 < FS_TARGET <= FS_PPG:
        raise ValueError("Invalid target sampling frequency")
    for subject_folder in sorted(ALIGNED_ROOT.iterdir(), key=lambda p: p.name):
        if not subject_folder.is_dir() or subject_folder.name in SKIP_SUBJECTS:
            continue
        process_subject(subject_folder.name)
    print("EEG + PPG preprocessing complete.")


if __name__ == "__main__":
    main()
