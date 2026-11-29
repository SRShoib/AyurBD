"""CUDA smoke test for the training machine."""
import pytest
import torch


@pytest.mark.gpu
def test_cuda_available_and_usable() -> None:
    """CUDA is visible to PyTorch and a small matmul runs on the GPU."""
    assert torch.cuda.is_available()
    x = torch.randn(64, 64, device="cuda")
    assert (x @ x).shape == (64, 64)
