"""Time-frequency dual-path RNN modelling module for BandIt v2."""

import torch
from torch import nn
from torch.nn.modules import rnn
from torch.utils.checkpoint import checkpoint_sequential


class TimeFrequencyModellingModule(nn.Module):
    pass


class ResidualRNN(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        rnn_dim: int,
        bidirectional: bool = True,
        rnn_type: str = "LSTM",
        use_batch_trick: bool = True,
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        assert use_layer_norm
        assert use_batch_trick

        self.use_layer_norm = use_layer_norm
        self.norm = nn.LayerNorm(emb_dim)
        self.rnn = rnn.__dict__[rnn_type](
            input_size=emb_dim,
            hidden_size=rnn_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.fc = nn.Linear(
            in_features=rnn_dim * (2 if bidirectional else 1),
            out_features=emb_dim,
        )
        self.use_batch_trick = use_batch_trick

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z0 = z
        z = self.norm(z)
        batch, n_uncrossed, n_across, emb_dim = z.shape
        z = torch.reshape(z, (batch * n_uncrossed, n_across, emb_dim))
        z = self.rnn(z)[0]
        z = torch.reshape(z, (batch, n_uncrossed, n_across, -1))
        z = self.fc(z)
        return z + z0


class Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z.transpose(self.dim0, self.dim1)


class SeqBandModellingModule(TimeFrequencyModellingModule):
    def __init__(
        self,
        n_modules: int = 12,
        emb_dim: int = 128,
        rnn_dim: int = 256,
        bidirectional: bool = True,
        rnn_type: str = "LSTM",
        parallel_mode: bool = False,
    ) -> None:
        super().__init__()
        self.n_modules = n_modules
        self.parallel_mode = parallel_mode

        if parallel_mode:
            self.seqband = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            ResidualRNN(
                                emb_dim=emb_dim,
                                rnn_dim=rnn_dim,
                                bidirectional=bidirectional,
                                rnn_type=rnn_type,
                            ),
                            ResidualRNN(
                                emb_dim=emb_dim,
                                rnn_dim=rnn_dim,
                                bidirectional=bidirectional,
                                rnn_type=rnn_type,
                            ),
                        ]
                    )
                    for _ in range(n_modules)
                ]
            )
        else:
            seqband = []
            for _ in range(2 * n_modules):
                seqband.extend(
                    [
                        ResidualRNN(
                            emb_dim=emb_dim,
                            rnn_dim=rnn_dim,
                            bidirectional=bidirectional,
                            rnn_type=rnn_type,
                        ),
                        Transpose(1, 2),
                    ]
                )
            self.seqband = nn.Sequential(*seqband)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.parallel_mode:
            for sbm_pair in self.seqband:
                zt = sbm_pair[0](z)
                zf = sbm_pair[1](z.transpose(1, 2))
                z = zt + zf.transpose(1, 2)
            return z

        if torch.is_grad_enabled():
            return checkpoint_sequential(self.seqband, self.n_modules, z, use_reentrant=False)
        return self.seqband(z)
