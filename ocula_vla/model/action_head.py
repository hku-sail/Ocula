# Adapted from OpenVLA-OFT (moojink/openvla-oft, prismatic/models/action_heads.py)
# via StarVLA (starVLA/starVLA, starVLA/model/modules/action_model/MLP_ActionHeader.py).
# Copyright 2025 starVLA community. All rights reserved. Jinhui Ye, HKUST.
# MIT License
#
# Copyright (c) 2025 Moo Jin Kim, Chelsea Finn, Percy Liang
# Copyright (c) StarVLA Team.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE

"""Residual MLP with the original two-block action checkpoint layout."""

from torch import Tensor, nn


class _Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.ReLU())

    def forward(self, x: Tensor) -> Tensor:
        return self.ffn(x) + x


class _Regressor(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        width = 2 * dim
        self.layer_norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, width)
        self.relu = nn.ReLU()
        self.mlp_resnet_blocks = nn.Sequential(_Residual(width), _Residual(width))
        self.layer_norm2 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, 14)

    def forward(self, x: Tensor) -> Tensor:
        projected = self.relu(self.fc1(self.layer_norm1(x)))
        return self.fc2(self.layer_norm2(self.mlp_resnet_blocks(projected)))


class MLPActionHead(nn.Module):
    """Regress one 14-dimensional command per query token."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.model = _Regressor(dim)

    def forward(self, queries: Tensor) -> Tensor:
        batch, horizon, dim = queries.shape
        return self.model(queries.reshape(-1, dim)).view(batch, horizon, 14)
