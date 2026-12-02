
import scipy.io as sio
import numpy as np
import os
import pandas as pd
from scipy.signal import welch, butter, sosfiltfilt
import neurokit2 as nk


path = r"C:\Users\pipo\Datasets-Docs\Multimodal Dataset for Mixed Emotion Recognition\Aligned_data_001"
files = os.listdir(path)

save_path = r"C:\Users\pipo\Datasets-Docs\Multimodal Dataset for Mixed Emotion Recognition\preprocessed_GLHMM"
save_name = "DMER_GLHMM_features_new.npz"  # Don't forget to change the name of the file if you change the features or preprocessing steps

# =========================
# SETTINGS
# =========================
eeg_window = 4  # seconds
gsr_window = 4
ppg_window = 4

step = 0.5  # second

freq_bands = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta":  (13, 30),
    "Gamma": (30, 50)
}

for i in files:
    # EEG, GSR, and PPG data loading
    if i == "2" or i == "35":
        continue  # Skip subjects 2 and 35 due to missing data
    else:
        print(f"################ Processing subject {i}...")
        subject_id = i
        path_data = f"C:\\Users\\pipo\\Datasets-Docs\\Multimodal Dataset for Mixed Emotion Recognition\\Aligned_data_001\\{subject_id}"
        data = sio.loadmat(path_data + r"\datas.mat")

        # Behavioral data loading
        path_behave_VAD = f"C:\\Users\\pipo\\Datasets-Docs\\Multimodal Dataset for Mixed Emotion Recognition\\behave_data\\behave_GLHMM_subject_{subject_id}\\Arousal_Valence.csv"
        path_behave_Emotion = f"C:\\Users\\pipo\\Datasets-Docs\\Multimodal Dataset for Mixed Emotion Recognition\\behave_data\\behave_GLHMM_subject_{subject_id}\\Emotions.csv"
        path_behave_PANAS = f"C:\\Users\\pipo\\Datasets-Docs\\Multimodal Dataset for Mixed Emotion Recognition\\behave_data\\behave_GLHMM_subject_{subject_id}\\Panas.csv"

        eeg = data["eeg_datas"]
        gsr = data["gsr_datas"]
        ppg = data["ppg_datas"]

        fs_eeg = 300
        fs_gsr = 4
        fs_ppg = 100

        eeg_trials = []
        gsr_trials = []
        ppg_trials = []

        behave_VAD = pd.read_csv(path_behave_VAD, header=None).to_numpy()
        behave_Emotion = pd.read_csv(path_behave_Emotion, header=None).to_numpy()
        behave_PANAS = pd.read_csv(path_behave_PANAS, header=None).to_numpy()

        behave_VAD_trials = [] # Valence, Arousal, Dominance values for each trial
        behave_Emotion_trials = [] # amusement and disgust values for each trial
        behave_PANAS_trials = [] # PANAS values for each trial

        for vid in range(32):
            # EEG: 18 channels
            eeg_trial = eeg[:18, eeg[-2, :] == vid]

            # GSR: 1 channel
            gsr_trial = gsr[:1, gsr[-2, :] == vid]

            # PPG: 1 channel
            ppg_trial = ppg[:1, ppg[-2, :] == vid]
            
            # Map 1st column of behavioral data to the corresponding video ID
            VAD_trial = behave_VAD[behave_VAD[:, 0] == vid, 1:]
            Emotion_trial = behave_Emotion[behave_Emotion[:, 0] == vid, 1:]
            PANAS_trial = behave_PANAS[behave_PANAS[:, 0] == vid, 1:]

            eeg_trials.append(eeg_trial)
            gsr_trials.append(gsr_trial)
            ppg_trials.append(ppg_trial)
            
            behave_VAD_trials.append(VAD_trial)
            behave_Emotion_trials.append(Emotion_trial)
            behave_PANAS_trials.append(PANAS_trial)
            

       # =========================
        # FEATURE STORAGE
        # =========================
        eeg_features = []
        gsr_features = []
        ppg_features = []

        trial_lengths = []
        feature_times = []
        trial_ids = []

        # =========================
        # EXTRACT FEATURES
        # =========================
        for vid in range(32):

            eeg_trial = eeg_trials[vid]
            gsr_trial = gsr_trials[vid]
            ppg_trial = ppg_trials[vid]

            # Common duration
            duration = int(min(
                eeg_trial.shape[1] / fs_eeg,
                gsr_trial.shape[1] / fs_gsr,
                ppg_trial.shape[1] / fs_ppg
            ))

            # Align ends of recordings
            eeg_trial = eeg_trial[:, -duration * fs_eeg:]
            gsr_trial = gsr_trial[:, -duration * fs_gsr:]
            ppg_trial = ppg_trial[:, -duration * fs_ppg:]

            # ==========================================
            # PREPROCESS GSR - ONCE PER TRIAL
            # ==========================================

            gsr_raw = gsr_trial[0].astype(float)

            # Low-pass filter appropriate for fs_gsr = 4 Hz
            sos = butter(
                2,
                1.0,
                btype="lowpass",
                fs=fs_gsr,
                output="sos"
            )

            gsr_clean = sosfiltfilt(sos, gsr_raw)

            # Separate tonic SCL and phasic SCR components
            gsr_components = nk.eda_phasic(
                gsr_clean,
                sampling_rate=fs_gsr,
                method="highpass"
            )

            gsr_tonic = gsr_components["EDA_Tonic"].to_numpy()
            gsr_phasic = gsr_components["EDA_Phasic"].to_numpy()

            # Detect SCR peaks across the entire trial
            # scr_signals, scr_info = nk.eda_peaks(
            #     gsr_phasic,
            #     sampling_rate=fs_gsr,
            #     amplitude_min=0.1
            # )

            # scr_peak_samples = np.flatnonzero(
            #     scr_signals["SCR_Peaks"].to_numpy() == 1
            # )

            # scr_amplitudes = (
            #     scr_signals["SCR_Amplitude"]
            #     .to_numpy()[scr_peak_samples]
            # )

            # ==========================================
            # PREPROCESS PPG - ONCE PER TRIAL
            # ==========================================

            ppg_raw = ppg_trial[0].astype(float)

            # Clean PPG signal
            ppg_clean = nk.ppg_clean(
                ppg_raw,
                sampling_rate=fs_ppg
            )

            # Detect systolic peaks
            ppg_info = nk.ppg_findpeaks(
                ppg_clean,
                sampling_rate=fs_ppg
            )

            ppg_peak_samples = np.asarray(
                ppg_info["PPG_Peaks"],
                dtype=int
            )

            # Calculate pulse amplitudes:
            # systolic peak - preceding interbeat trough
            pulse_amplitudes = []

            for i in range(1, len(ppg_peak_samples)):

                previous_peak = ppg_peak_samples[i - 1]
                current_peak = ppg_peak_samples[i]

                trough = np.min(
                    ppg_clean[previous_peak:current_peak + 1]
                )

                amplitude = ppg_clean[current_peak] - trough

                pulse_amplitudes.append(amplitude)

            pulse_amplitudes = np.asarray(pulse_amplitudes)

            # Amplitude associated with the second peak
            pulse_amplitude_samples = ppg_peak_samples[1:]

            # ==========================================
            # FEATURE EXTRACTION
            # ==========================================

            eeg_fea_trial = []
            gsr_fea_trial = []
            ppg_fea_trial = []

            times = np.arange(
                max(eeg_window, gsr_window, ppg_window),
                duration + step / 2,
                step
            )

            for t in times:

                # =========================
                # EEG FEATURES
                # =========================

                eeg_start = int(round((t - eeg_window) * fs_eeg))
                eeg_end = int(round(t * fs_eeg))

                eeg_seg = eeg_trial[:, eeg_start:eeg_end]

                freqs, psd = welch(
                    eeg_seg,
                    fs=fs_eeg,
                    nperseg=eeg_seg.shape[1],
                    axis=1
                )

                eeg_fea = []

                for band, (low, high) in freq_bands.items():

                    mask = (freqs >= low) & (freqs < high)

                    band_power = (
                        psd[:, mask].sum(axis=1)
                        * (freqs[1] - freqs[0])
                    )

                    log_power = np.log10(band_power + 1e-18)

                    eeg_fea.extend(log_power)

                eeg_fea_trial.append(eeg_fea)

                # =========================
                # GSR FEATURES
                # =========================

                gsr_start = int(round((t - gsr_window) * fs_gsr))
                gsr_end = int(round(t * fs_gsr))

                tonic_seg = gsr_tonic[gsr_start:gsr_end]
                phasic_seg = gsr_phasic[gsr_start:gsr_end]

                # 1. Tonic SCL
                scl_mean = np.mean(tonic_seg)

                # 2. SCR amplitude (maximum detected event amplitude)
                # scr_mask = (
                #     (scr_peak_samples >= gsr_start) &
                #     (scr_peak_samples < gsr_end)
                # )

                # if np.any(scr_mask):
                #     scr_amplitude = np.max(
                #         scr_amplitudes[scr_mask]
                #     )
                # else:
                #     scr_amplitude = 0.0
                    
                # 3. Continuous positive phasic activity
                phasic_activity = np.mean(
                    np.maximum(phasic_seg, 0)
                )


                gsr_fea_trial.append([
                    scl_mean,
                    phasic_activity
                ])

                # =========================
                # PPG FEATURES
                # =========================

                ppg_start = int(round((t - ppg_window) * fs_ppg))
                ppg_end = int(round(t * fs_ppg))

                # Select systolic peaks inside window
                ppg_mask = (
                    (ppg_peak_samples >= ppg_start) &
                    (ppg_peak_samples < ppg_end)
                )

                window_peaks = ppg_peak_samples[ppg_mask]

                # 1. HEART RATE
                if len(window_peaks) >= 3:

                    ibi = np.diff(window_peaks) / fs_ppg

                    # Keep intervals corresponding to 40-180 BPM
                    ibi = ibi[
                        (ibi >= 60 / 180) &
                        (ibi <= 60 / 40)
                    ]

                    if len(ibi) > 0:
                        heart_rate = 60 / np.mean(ibi)
                    else:
                        heart_rate = np.nan

                else:
                    heart_rate = np.nan

                # 2. PULSE AMPLITUDE
                amp_mask = (
                    (pulse_amplitude_samples >= ppg_start) &
                    (pulse_amplitude_samples < ppg_end)
                )

                window_amplitudes = pulse_amplitudes[amp_mask]

                if len(window_amplitudes) > 0:
                    pulse_amplitude = np.mean(window_amplitudes)
                else:
                    pulse_amplitude = np.nan

                ppg_fea_trial.append([
                    heart_rate,
                    pulse_amplitude
                ])

            # =========================
            # CONVERT FEATURES TO ARRAYS
            # =========================

            eeg_fea_trial = np.asarray(eeg_fea_trial, dtype=float)
            gsr_fea_trial = np.asarray(gsr_fea_trial, dtype=float)
            ppg_fea_trial = np.asarray(ppg_fea_trial, dtype=float)

            # ==========================================
            # HANDLE MISSING PPG FEATURES
            # ==========================================
            # Interpolate only WITHIN the current trial.
            # Do not interpolate across different videos.

            for col in range(ppg_fea_trial.shape[1]):

                values = ppg_fea_trial[:, col]
                valid = np.isfinite(values)

                if not valid.any():
                    raise ValueError(
                        f"Trial {vid}: no valid PPG feature "
                        f"in column {col}. Inspect PPG signal."
                    )

                if not valid.all():

                    ppg_fea_trial[:, col] = np.interp(
                        np.arange(len(values)),
                        np.flatnonzero(valid),
                        values[valid]
                    )

            # =========================
            # STORE TRIAL FEATURES
            # =========================

            eeg_features.append(eeg_fea_trial)
            gsr_features.append(gsr_fea_trial)
            ppg_features.append(ppg_fea_trial)

            trial_lengths.append(len(times))
            feature_times.append(times)

            trial_ids.append(
                np.full(len(times), vid)
            )



        print("Feature extraction completed!")
            
        EEG = np.concatenate(eeg_features, axis=0)
        GSR = np.concatenate(gsr_features, axis=0)
        PPG = np.concatenate(ppg_features, axis=0)

        # GLHMM inputs
        Y = EEG
        X = np.concatenate([GSR, PPG], axis=1)

        # Keep video IDs
        video_ids_features = np.concatenate(trial_ids)
        
        
        import numpy as np
        from sklearn.preprocessing import StandardScaler

        # Check for invalid values
        assert np.isfinite(Y).all(), "EEG contains NaN or Inf"
        assert np.isfinite(X).all(), "GSR/PPG contains NaN or Inf"

        # Initialize scalers
        scaler_eeg = StandardScaler()
        scaler_physio = StandardScaler()

        # Standardize each feature across all trials
        Y_std = scaler_eeg.fit_transform(Y)
        X_std = scaler_physio.fit_transform(X)
        
        
        # indices set fot GLHMM
        end_indices = np.cumsum(trial_lengths)
        start_indices = np.concatenate([[0], end_indices[:-1]])

        indices = np.column_stack([
            start_indices,
            end_indices
        ])

        print("Indices:", indices.shape)
        # print(indices)
        
        # Labeling for each trial
        trial_labels = np.array(
            [0]*8 + [1]*8 + [2]*16
        )

        # Label for every feature time point
        emotion_labels = np.concatenate([
            np.full(trial_lengths[i], trial_labels[i])
            for i in range(32)
        ])
        
        save_path_subject = os.path.join(save_path, f"subject_{subject_id}")
        ## Making folder to save data
        if not os.path.exists(save_path_subject):
            os.makedirs(save_path_subject)

        #### saving data
        np.savez_compressed(
            os.path.join(save_path_subject, save_name),
            X=X_std,
            Y=Y_std,
            indices=indices,
            emotion_labels=emotion_labels,
            trial_labels=trial_labels,
            video_ids=video_ids_features,
            VAD=behave_VAD_trials,
            Emotion=behave_Emotion_trials,
            PANAS=behave_PANAS_trials
        )

