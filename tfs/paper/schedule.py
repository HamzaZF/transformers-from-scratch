"""The learning-rate schedule of the paper (section 5.3)."""

from __future__ import annotations


# region: noam
def noam_lr(step: int, d_model: int, warmup_steps: int = 4000) -> float:
    """lrate = d_model^-0.5 * min(step^-0.5, step * warmup_steps^-1.5)

    Linear warm-up for `warmup_steps` steps, then decay proportional to the
    inverse square root of the step number. The two branches meet at
    step == warmup_steps, where the rate peaks at (d_model * warmup_steps)^-0.5.
    """
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup_steps ** -1.5)
# endregion: noam
