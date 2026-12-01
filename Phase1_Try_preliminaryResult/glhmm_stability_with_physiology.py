"""State-number stability selection for an EEG + physiology Gaussian-linear HMM.

This is a standalone adaptation of GLHMM's ``utils.run_stability_training``.
It uses a state-dependent regression from X (physiology) to Y (EEG features).
"""

from pathlib import Path
import pickle

import numpy as np

from glhmm import glhmm, utils


def run_stability_training_glhmm(
    Y,
    indices,
    state_range,
    n_repeats,
    save_dir,
    *,
    X,
    log_preprocX=None,
    log_preprocY=None,
    covtype="full",
    model_mean="no",
    model_beta="state",
    options=None,
):
    """Train a Gaussian-linear HMM repeatedly for several numbers of states.

    Parameters
    ----------
    Y : ndarray, shape (T, n_eeg_features)
        EEG features concatenated across trials/sessions.
    indices : ndarray, shape (n_segments, 2)
        Start-inclusive and stop-exclusive segment boundaries in BOTH X and Y.
    state_range : iterable of int
        Candidate numbers of hidden states.
    n_repeats : int
        Independent random initializations for each candidate K; at least 2.
    save_dir : str or Path
        New output directory for the trained models and summary_results.pkl.
        Files with the same names are overwritten if already present.
    X : ndarray, shape (T, n_physio_features)
        Physiological features, already aligned to Y's sampling grid.
    log_preprocX, log_preprocY : dict or None
        Separate preprocessing logs for the physiological and EEG matrices.
    covtype, model_mean, model_beta : str
        Parameters of glhmm.glhmm. Use model_beta='state' for a separate
        physiology-to-EEG regression in each HMM state, or 'shared' for one
        common regression across states. Both use X; 'no' does not.
    options : dict or None
        Training options. Defaults keep all K states active during comparison.

    Returns
    -------
    results : dict
        For each K: {'similarity_scores': [...], 'FE': [array, ...]}.
        Gamma similarity is calculated for every pair of independent runs.
    """
    Y = np.asarray(Y)
    X = np.asarray(X)
    indices = np.asarray(indices)
    state_range = tuple(int(k) for k in state_range)

    if Y.ndim != 2 or X.ndim != 2:
        raise ValueError("X and Y must both be 2-D arrays: (samples, features).")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"X and Y must have matching time points; got "
            f"X={X.shape[0]}, Y={Y.shape[0]}. Align modalities first."
        )
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("X and Y must not contain NaN or infinite values.")
    if indices.ndim != 2 or indices.shape[1] != 2 or len(indices) == 0:
        raise ValueError("indices must have shape (n_segments, 2).")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("indices must contain integer sample boundaries.")
    if (
        indices[0, 0] != 0
        or indices[-1, 1] != Y.shape[0]
        or np.any(indices[:, 1] <= indices[:, 0])
        or np.any(indices[1:, 0] != indices[:-1, 1])
    ):
        raise ValueError("indices must cover all samples with valid consecutive segments.")
    if len(state_range) == 0 or any(k < 2 for k in state_range):
        raise ValueError("state_range must contain integers >= 2.")
    if n_repeats < 2:
        raise ValueError("n_repeats must be >= 2 to measure solution stability.")
    if model_beta not in {"state", "shared"}:
        raise ValueError("Set model_beta='state' or 'shared' to use physiology X.")

    train_options = (
        {"cyc": 500, "min_cyc": 25, "tol": 1e-5,
         "verbose": False, "deactivate_states": False}
        if options is None
        else dict(options)
    )

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    results = {k: {"similarity_scores": [], "FE": []} for k in state_range}

    for k in state_range:
        print(f"Training GLHMM with {k} states ({n_repeats} repetitions)...")
        gammas = []

        for repeat in range(n_repeats):
            # Same initialization scheme as the original GLHMM helper.
            np.random.seed(repeat)

            hmm = glhmm.glhmm(
                K=k,
                covtype=covtype,
                model_mean=model_mean,
                model_beta=model_beta,
                preproclogX=log_preprocX,
                preproclogY=log_preprocY,
            )

            gamma, _, free_energy = hmm.train(
                X=X, Y=Y, indices=indices, options=train_options.copy()
            )

            output = save_dir / f"hmm_K{k}_rep{repeat + 1}.pkl"
            with output.open("wb") as f:
                pickle.dump(
                    {"hmm": hmm, "Gamma": gamma, "FE": free_energy}, f
                )

            results[k]["FE"].append(free_energy)
            gammas.append(gamma)
            final_fe = float(np.asarray(free_energy).ravel()[-1])
            print(f"  K={k} rep={repeat + 1}/{n_repeats} FE={final_fe:.2f}",
                  flush=True)

        for i in range(len(gammas)):
            for j in range(i + 1, len(gammas)):
                similarity, _, _ = utils.get_gamma_similarity(
                    gammas[i], gammas[j]
                )
                results[k]["similarity_scores"].append(float(similarity))

        scores = results[k]["similarity_scores"]
        print(
            f"  K={k}: {len(scores)} pairwise similarities, "
            f"mean={np.mean(scores):.4f}", flush=True
        )

    with (save_dir / "summary_results.pkl").open("wb") as f:
        pickle.dump(results, f)

    print("Training complete.")
    return results
