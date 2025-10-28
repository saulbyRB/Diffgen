# tests/diffusion/test_gaussian_diffusions.py

import torch
import pytest

from ..diffusion import VE, VP, SubVP

@pytest.mark.parametrize("DiffusionClass", [VE, VP, SubVP])
def test_diffusion_process_well_defined(DiffusionClass):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    diffusion = DiffusionClass(device=device)

    # Generate dummy x_0 and times
    x_0 = torch.randn(2, 3, 32, 32, device=device)
    t = torch.rand(2, device=device)  # two random times

    # Check mu_t and sigma_t are implemented and return correct shapes
    mu = diffusion.mu_t(x_0, t)
    sigma = diffusion.sigma_t(t)

    assert mu.shape == x_0.shape, "mu_t must return same shape as x_0"
    assert sigma.shape == t.shape, "sigma_t must return shape matching time batch"
    assert mu.dtype == x_0.dtype, "mu_t should return same dtype as x_0"
    assert sigma.dtype == t.dtype, "sigma_t should return same dtype as t"
    assert torch.all(sigma > 0), "All sigma values must be positive"
