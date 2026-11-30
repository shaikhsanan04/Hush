"""BandIt v2 3-stem cinematic source separation (speech, music, sfx)."""

from pathlib import Path
import threading
from typing import Optional

import requests
import torch

from ..config import BANDIT_CKPT_FILENAME, BANDIT_CKPT_URL, BANDIT_SAMPLE_RATE, get_model_cache_dir
from .bandit import Bandit

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Optional[Bandit] = None
_CACHED_DEVICE: Optional[str] = None


def get_bandit_checkpoint_path() -> Path:
    """Returns local path to bandit_v2_multi.ckpt, downloading if not yet cached."""
    cache_dir = get_model_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cache_dir / BANDIT_CKPT_FILENAME

    if ckpt_path.is_file() and ckpt_path.stat().st_size > 1_000_000:
        return ckpt_path

    tmp_path = ckpt_path.with_suffix(".tmp")
    with requests.get(BANDIT_CKPT_URL, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp_path.replace(ckpt_path)
    return ckpt_path


def load_bandit_v2_model(device: Optional[str] = None) -> Bandit:
    """Loads and caches the BandIt v2 multi-stem model in eval mode."""
    global _CACHED_MODEL, _CACHED_DEVICE

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_DEVICE == target_device:
            return _CACHED_MODEL

        ckpt_path = get_bandit_checkpoint_path()
        model = Bandit(
            in_channels=1,
            stems=["speech", "music", "sfx"],
            band_type="musical",
            n_bands=64,
            normalize_channel_independently=False,
            treat_channel_as_feature=True,
            n_sqm_modules=8,
            emb_dim=128,
            rnn_dim=256,
            bidirectional=True,
            rnn_type="GRU",
            mlp_dim=512,
            hidden_activation="Tanh",
            complex_mask=True,
            use_freq_weights=True,
            n_fft=2048,
            win_length=2048,
            hop_length=512,
            window_fn="hann_window",
            power=None,
            center=True,
            normalized=True,
            pad_mode="reflect",
            onesided=True,
            fs=BANDIT_SAMPLE_RATE,
        )
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict, strict=True)
        model.to(target_device)
        model.eval()

        _CACHED_MODEL = model
        _CACHED_DEVICE = target_device
        return model


__all__ = ["Bandit", "get_bandit_checkpoint_path", "load_bandit_v2_model"]
