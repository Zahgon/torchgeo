# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Loss functions for learing on the prior."""

import torch
import torch.nn.functional as F
from torch.nn.modules import Module


class QRLoss(Module):
    """The QR (forward) loss between class probabilities and predictions.

    This loss is defined in `'Resolving label uncertainty with implicit generative
    models' <https://openreview.net/forum?id=AEa_UepnMDX>`_.

    .. versionadded:: 0.2
    """

    def __init__(self, eps: float = 1e-8) -> None:
        """Initialize a new QRLoss instance.

        Args:
            eps: small constant for numerical stability to prevent log(0) when computing the loss.
                Must be greater than or equal to 0.

        Raises:
            ValueError: If eps is less than 0.

        .. versionadded:: 0.8
           The *eps* parameter.
        """
        if not 0.0 <= eps:
            raise ValueError(f'Invalid epsilon value: {eps}')

        super().__init__()
        self.eps = eps

    def forward(self, probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Computes the QR (forwards) loss on prior.

        Args:
            probs: probabilities of predictions, expected shape B x C x H x W.
            target: prior probabilities, expected shape B x C x H x W.

        Returns:
            qr loss

        .. versionadded:: 0.8
           The *eps* parameter.
        """
        pass


class RQLoss(Module):
    """The RQ (backwards) loss between class probabilities and predictions.

    This loss is defined in `'Resolving label uncertainty with implicit generative
    models' <https://openreview.net/forum?id=AEa_UepnMDX>`_.

    .. versionadded:: 0.2
    """

    def __init__(self, eps: float = 1e-8) -> None:
        """Initialize a new RQLoss instance.

        Args:
            eps: small constant for numerical stability to prevent division by zero
                and log(0) when computing the loss. Must be greater than or equal to 0.

        Raises:
            ValueError: If eps is less than 0.
        """
        if not 0.0 <= eps:
            raise ValueError(f'Invalid epsilon value: {eps}')

        super().__init__()
        self.eps = eps

    def forward(self, probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Computes the RQ (backwards) loss on prior.

        Args:
            probs: probabilities of predictions, expected shape B x C x H x W
            target: prior probabilities, expected shape B x C x H x W

        Returns:
            qr loss
        """
        pass
