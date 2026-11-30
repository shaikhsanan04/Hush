"""Pure-PyTorch BandIt v2 model for 3-stem cinematic separation (speech, music, sfx).

Adapted from kwatcharasupat/bandit-v2 (Apache-2.0) and ZFTurbo/Music-Source-Separation-Training,
with torchaudio/pytorch_lightning replaced by native torch.stft / torch.istft and nn.Module.
"""

from typing import Dict, List, Optional

import torch
from torch import nn

from .bandsplit import BandSplitModule
from .maskestim import OverlappingMaskEstimationModule
from .tfmodel import SeqBandModellingModule
from .utils import MusicalBandsplitSpecification


class TorchSpectrogram(nn.Module):
    """Drop-in replacement for torchaudio.transforms.Spectrogram(power=None)."""

    def __init__(
        self,
        n_fft: int = 2048,
        win_length: Optional[int] = None,
        hop_length: int = 512,
        window_fn=torch.hann_window,
        normalized: bool = True,
        wkwargs: Optional[Dict] = None,
        center: bool = True,
        pad_mode: str = "reflect",
        onesided: bool = True,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length
        self.normalized = normalized
        self.center = center
        self.pad_mode = pad_mode
        self.onesided = onesided
        win = window_fn(self.win_length, **(wkwargs or {}))
        self.register_buffer("window", win)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        shape = waveform.size()
        waveform = waveform.reshape(-1, shape[-1])
        spec = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            pad_mode=self.pad_mode,
            normalized=self.normalized,
            onesided=self.onesided,
            return_complex=True,
        )
        return spec.reshape(shape[:-1] + spec.shape[-2:])


class TorchInverseSpectrogram(nn.Module):
    """Drop-in replacement for torchaudio.transforms.InverseSpectrogram."""

    def __init__(
        self,
        n_fft: int = 2048,
        win_length: Optional[int] = None,
        hop_length: int = 512,
        window_fn=torch.hann_window,
        normalized: bool = True,
        wkwargs: Optional[Dict] = None,
        center: bool = True,
        onesided: bool = True,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length
        self.normalized = normalized
        self.center = center
        self.onesided = onesided
        win = window_fn(self.win_length, **(wkwargs or {}))
        self.register_buffer("window", win)

    def forward(self, spectrogram: torch.Tensor, length: Optional[int] = None) -> torch.Tensor:
        shape = spectrogram.size()
        spec = spectrogram.reshape(-1, shape[-2], shape[-1])
        wav = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            normalized=self.normalized,
            onesided=self.onesided,
            length=length,
        )
        return wav.reshape(shape[:-2] + wav.shape[-1:])


class BaseBandit(nn.Module):
    def __init__(
        self,
        in_channels: int,
        fs: int,
        band_type: str = "musical",
        n_bands: int = 64,
        require_no_overlap: bool = False,
        require_no_gap: bool = True,
        normalize_channel_independently: bool = False,
        treat_channel_as_feature: bool = True,
        n_sqm_modules: int = 8,
        emb_dim: int = 128,
        rnn_dim: int = 256,
        bidirectional: bool = True,
        rnn_type: str = "GRU",
        n_fft: int = 2048,
        win_length: Optional[int] = 2048,
        hop_length: int = 512,
        window_fn: str = "hann_window",
        wkwargs: Optional[Dict] = None,
        power: Optional[int] = None,
        center: bool = True,
        normalized: bool = True,
        pad_mode: str = "reflect",
        onesided: bool = True,
    ) -> None:
        super().__init__()
        assert power is None
        self.in_channels = in_channels

        win_callable = getattr(torch, window_fn)
        self.stft = TorchSpectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            window_fn=win_callable,
            wkwargs=wkwargs,
            normalized=normalized,
            center=center,
            pad_mode=pad_mode,
            onesided=onesided,
        )
        self.istft = TorchInverseSpectrogram(
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            window_fn=win_callable,
            wkwargs=wkwargs,
            normalized=normalized,
            center=center,
            onesided=onesided,
        )

        assert band_type == "musical"
        self.band_specs = MusicalBandsplitSpecification(nfft=n_fft, fs=fs, n_bands=n_bands)
        self.band_split = BandSplitModule(
            in_channels=in_channels,
            band_specs=self.band_specs.get_band_specs(),
            require_no_overlap=require_no_overlap,
            require_no_gap=require_no_gap,
            normalize_channel_independently=normalize_channel_independently,
            treat_channel_as_feature=treat_channel_as_feature,
            emb_dim=emb_dim,
        )
        self.tf_model = SeqBandModellingModule(
            n_modules=n_sqm_modules,
            emb_dim=emb_dim,
            rnn_dim=rnn_dim,
            bidirectional=bidirectional,
            rnn_type=rnn_type,
        )

    def mask(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return x * m

    def encode(self, audio: torch.Tensor):
        x = self.stft(audio)
        length = audio.shape[-1]
        z = self.band_split(x)
        q = self.tf_model(z)
        return x, q, length


class Bandit(BaseBandit):
    def __init__(
        self,
        in_channels: int = 1,
        stems: Optional[List[str]] = None,
        band_type: str = "musical",
        n_bands: int = 64,
        require_no_overlap: bool = False,
        require_no_gap: bool = True,
        normalize_channel_independently: bool = False,
        treat_channel_as_feature: bool = True,
        n_sqm_modules: int = 8,
        emb_dim: int = 128,
        rnn_dim: int = 256,
        bidirectional: bool = True,
        rnn_type: str = "GRU",
        mlp_dim: int = 512,
        hidden_activation: str = "Tanh",
        hidden_activation_kwargs: Optional[Dict] = None,
        complex_mask: bool = True,
        use_freq_weights: bool = True,
        n_fft: int = 2048,
        win_length: Optional[int] = 2048,
        hop_length: int = 512,
        window_fn: str = "hann_window",
        wkwargs: Optional[Dict] = None,
        power: Optional[int] = None,
        center: bool = True,
        normalized: bool = True,
        pad_mode: str = "reflect",
        onesided: bool = True,
        fs: int = 48000,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            fs=fs,
            band_type=band_type,
            n_bands=n_bands,
            require_no_overlap=require_no_overlap,
            require_no_gap=require_no_gap,
            normalize_channel_independently=normalize_channel_independently,
            treat_channel_as_feature=treat_channel_as_feature,
            n_sqm_modules=n_sqm_modules,
            emb_dim=emb_dim,
            rnn_dim=rnn_dim,
            bidirectional=bidirectional,
            rnn_type=rnn_type,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            window_fn=window_fn,
            wkwargs=wkwargs,
            power=power,
            center=center,
            normalized=normalized,
            pad_mode=pad_mode,
            onesided=onesided,
        )

        self.stems = stems or ["speech", "music", "sfx"]
        self.mask_estim = nn.ModuleDict(
            {
                stem: OverlappingMaskEstimationModule(
                    band_specs=self.band_specs.get_band_specs(),
                    freq_weights=self.band_specs.get_freq_weights(),
                    n_freq=n_fft // 2 + 1,
                    emb_dim=emb_dim,
                    mlp_dim=mlp_dim,
                    in_channels=in_channels,
                    hidden_activation=hidden_activation,
                    hidden_activation_kwargs=hidden_activation_kwargs or {},
                    complex_mask=complex_mask,
                    use_freq_weights=use_freq_weights,
                )
                for stem in self.stems
            }
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Separates audio tensor of shape (batch, channels, samples) into
        shape (batch, num_stems, channels, samples) ordered as self.stems.
        """
        init_shape = audio.shape
        mono = audio.reshape(-1, 1, init_shape[-1])
        x, q, length = self.encode(mono)

        outputs = []
        for stem in self.stems:
            m = self.mask_estim[stem](q)
            s = self.mask(x, m.to(x.dtype)).reshape(x.shape)
            est = self.istft(s, length).reshape(init_shape[0], init_shape[1], init_shape[2])
            outputs.append(est)

        return torch.stack(outputs, dim=1)
