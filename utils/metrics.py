"""Evaluation helpers for paired low-light enhancement experiments.

The functions in this module keep LPIPS, model-complexity reporting, and CSV
recording outside the model and training implementations.
"""

import csv
import os

import torch
import torch.nn as nn


class LPIPSMetric:
    """Compute LPIPS for tensors in the image range [0, 1].

    Args:
        device: Device on which the LPIPS network is evaluated.
        net: LPIPS backbone name supported by the ``lpips`` package.
    """

    def __init__(self, device, net='alex'):
        try:
            import lpips
        except ImportError as error:
            raise ImportError(
                'LPIPS evaluation requires the "lpips" package. '
                'Run "pip install -r requirements.txt" before testing.'
            ) from error

        self.device = device
        self.model = lpips.LPIPS(net=net).to(device)
        self.model.eval()

    def __call__(self, prediction, target):
        """Return a scalar LPIPS score for one RGB prediction/target pair."""
        if prediction.dim() == 3:
            prediction = prediction.unsqueeze(0)
        if target.dim() == 3:
            target = target.unsqueeze(0)

        # LPIPS expects RGB tensors normalized to [-1, 1].
        prediction = prediction.to(self.device).float().mul(2.0).sub(1.0)
        target = target.to(self.device).float().mul(2.0).sub(1.0)
        with torch.no_grad():
            return self.model(prediction, target).mean().item()


def calculate_model_complexity(network, input_size):
    """Return parameter count and FLOPs for the two-input enhancement network.

    Args:
        network: Generator or a DataParallel-wrapped generator.
        input_size: Two-item ``(height, width)`` sequence used by inference.

    Returns:
        A tuple ``(params_m, flops_g, note)``. FLOPs use ``2 * MACs``.
    """
    try:
        from thop import profile
    except ImportError as error:
        raise ImportError(
            'Complexity evaluation requires the "thop" package. '
            'Run "pip install -r requirements.txt" before testing.'
        ) from error

    if isinstance(network, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        network = network.module

    height, width = input_size
    parameter = next(network.parameters())
    image = torch.zeros(1, 3, height, width, device=parameter.device, dtype=parameter.dtype)
    mask = torch.zeros_like(image)
    was_training = network.training
    network.eval()
    with torch.no_grad():
        macs, _ = profile(network, inputs=(image, mask), verbose=False)
    network.train(was_training)

    params_m = sum(value.numel() for value in network.parameters()) / 1e6
    # THOP reports multiply-accumulate operations, so use the stated 2x conversion.
    flops_g = (2.0 * macs) / 1e9
    note = 'THOP MACs converted with FLOPs = 2 * MACs'
    return params_m, flops_g, note


def write_metric_csv(csv_path, record):
    """Write one dataset-level evaluation record to ``metric.csv``.

    Args:
        csv_path: Destination CSV file path.
        record: Mapping with the standard reproduction result fields.
    """
    fieldnames = [
        'dataset', 'train_split', 'test_split', 'psnr', 'ssim', 'lpips',
        'params_m', 'tflops_g', 'input_size', 'checkpoint',
        'enhanced_images', 'metric_source', 'complexity_tool',
        'complexity_note'
    ]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(record)
