import matplotlib.pyplot as plt
import torch
import pytest

from ..schedules import LinearSchedule, CosineSchedule, SigmoidSchedule

@pytest.mark.parametrize("ScheduleClass, params", [
    (LinearSchedule, {"beta_start": 0.0001, "beta_end": 0.02, "timesteps": 1000}),
    (CosineSchedule, {"timesteps": 1000, "s": 0.008}),
    (SigmoidSchedule, {"timesteps": 1000, "start": -3.0, "end": 3.0, "tau": 1.0}),
])
def test_beta_schedule_properties(ScheduleClass, params):
    schedule = ScheduleClass(**params)
    betas = schedule.get_beta_schedule()

    assert isinstance(betas, torch.Tensor), "Betas must be a tensor."
    assert betas.shape[0] == params["timesteps"], "Betas must match the number of timesteps."
    assert torch.all(betas >= 0), "Betas must be non-negative."
    assert not torch.isnan(betas).any(), "Betas must not contain NaNs."
    assert not torch.isinf(betas).any(), "Betas must not contain Infs."

def test_plot_baralphas():
    """
    Plot the cumulative product of alphas (baralphas) for various schedules.
    """
    diffusion_steps = 1000

    # Create schedules
    linear = LinearSchedule(beta_start=0.0001, beta_end=0.02, timesteps=diffusion_steps)
    cosine = CosineSchedule(timesteps=diffusion_steps, s=0.008)
    sigmoid = SigmoidSchedule(timesteps=diffusion_steps, steepness=12, shift_value=0.05)

    # Get betas
    baralphas_linear = linear.get_baralphas()
    baralphas_cosine = cosine.get_baralphas()
    baralphas_sigmoid = sigmoid.get_baralphas()

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(baralphas_cosine.numpy(), label="Cosine Schedule", color='orange')
    plt.plot(baralphas_linear.numpy(), label="Linear Schedule", color='blue')
    plt.plot(baralphas_sigmoid.numpy(), label="Sigmoid Schedule", color='green')

    plt.title(r"$\bar{\alpha}_t$ for various Diffusion Schedules")
    plt.xlabel("Diffusion Step (t/T)")
    plt.ylabel(r"$\bar{\alpha}_t$ Value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"plots/schedules_comparison.png")
