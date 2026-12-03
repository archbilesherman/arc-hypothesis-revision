"""Evaluation metrics for candidate-conditioned ARC predictions."""

import torch
from torch import Tensor


def final_candidate_indices(
    logits: Tensor,
    demo_mask: Tensor,
    candidate_mask: Tensor,
) -> Tensor:
    """Select the best real candidate at each episode's last real step."""
    if logits.ndim != 3:
        raise ValueError("logits must have shape [B, T, K]")

    batch_size, steps, candidates = logits.shape

    if demo_mask.shape != (batch_size, steps):
        raise ValueError("Invalid demo_mask shape")
    if candidate_mask.shape != (batch_size, candidates):
        raise ValueError("Invalid candidate_mask shape")
    if demo_mask.dtype != torch.bool or candidate_mask.dtype != torch.bool:
        raise TypeError("Masks must be boolean")
    if not demo_mask.any(dim=1).all():
        raise ValueError("Every episode needs demonstrations")
    if not candidate_mask.any(dim=1).all():
        raise ValueError("Every episode needs candidates")
    if (demo_mask[:, 1:] & ~demo_mask[:, :-1]).any():
        raise ValueError("Demonstration masks must be prefixes")

    final_steps = demo_mask.sum(dim=1) - 1

    final_logits = logits[
        torch.arange(batch_size, device=logits.device),
        final_steps,
    ]

    final_logits = final_logits.masked_fill(
        ~candidate_mask, float("-inf")
    )

    if not torch.isfinite(final_logits[candidate_mask]).all():
        raise ValueError("Valid final candidate logits must be finite")

    return final_logits.argmax(dim=-1)


def program_correct(
    predicted: Tensor,
    target: Tensor,
) -> Tensor:
    """Per-episode program classification correctness, [B] bool."""
    if predicted.ndim != 1 or predicted.shape != target.shape:
        raise ValueError("Program indices must both have shape [B]")

    return predicted == target


def grid_exact_matches(
    predicted: Tensor,
    target: Tensor,
) -> Tensor:
    """Per-episode whole-grid exact match, [B] bool."""
    if predicted.ndim != 3 or predicted.shape != target.shape:
        raise ValueError("Grids must both have shape [B, H, W]")

    return (predicted == target).all(dim=(1, 2))


def valid_space_mass(
    logits: Tensor,
    valid_masks: Tensor,
    demo_mask: Tensor,
    candidate_mask: Tensor,
) -> Tensor:
    """Probability mass on valid hypotheses after each demonstration.

    Returns [B, T], with zero for padded demonstration positions.
    """
    if logits.ndim != 3 or valid_masks.shape != logits.shape:
        raise ValueError("Expected matching [B, T, K] tensors")

    batch_size, steps, candidates = logits.shape

    if demo_mask.shape != (batch_size, steps):
        raise ValueError("Invalid demo_mask shape")
    if candidate_mask.shape != (batch_size, candidates):
        raise ValueError("Invalid candidate_mask shape")
    if (
        valid_masks.dtype != torch.bool
        or demo_mask.dtype != torch.bool
        or candidate_mask.dtype != torch.bool
    ):
        raise TypeError("All masks must be boolean")

    if not candidate_mask.any(dim=1).all():
        raise ValueError("Each episode needs real candidates")

    # Inactive time steps and padded candidates are ignored.
    scores = logits.masked_fill(
        ~demo_mask.unsqueeze(-1), 0.0
    )
    scores = scores.masked_fill(
        ~candidate_mask.unsqueeze(1), float("-inf")
    )

    probabilities = torch.softmax(scores, dim=-1)

    valid = (
        valid_masks
        & demo_mask.unsqueeze(-1)
        & candidate_mask.unsqueeze(1)
    )

    mass = (
        probabilities * valid.to(probabilities.dtype)
    ).sum(dim=-1)

    return mass.masked_fill(~demo_mask, 0.0)

def belief_metrics(
    logits: Tensor,
    soft_targets: Tensor,
    valid_masks: Tensor,
    demo_mask: Tensor,
    candidate_mask: Tensor,
) -> dict[str, tuple[Tensor, Tensor]]:
    """Calculate belief metrics and their eligibility masks.

    Each returned metric contains:
        values: [B, T]
        eligible: [B, T] boolean

    Conditional metrics are evaluated only when the
    corresponding event is possible.
    """
    real_candidates = candidate_mask[:, None, :]

    scores = logits.float().masked_fill(
        ~real_candidates,
        float("-inf"),
    )

    log_probs = torch.log_softmax(
        scores,
        dim=-1,
    )

    probs = log_probs.exp()

    # Avoid zero multiplied by negative infinity.
    safe_log_probs = log_probs.masked_fill(
        ~real_candidates,
        0.0,
    )

    targets = soft_targets.float()
    valid = valid_masks & real_candidates
    valid_counts = valid.sum(dim=-1)

    valid_mass = (
        probs * valid.float()
    ).sum(dim=-1)

    target_log_probs = targets.clamp_min(
        1e-12
    ).log()

    kl = (
        targets * (
            target_log_probs - safe_log_probs
        )
    ).sum(dim=-1).clamp_min(0.0)

    entropy = -(
        probs * safe_log_probs
    ).sum(dim=-1)

    target_entropy = -(
        targets * target_log_probs
    ).sum(dim=-1)

    entropy_error = (
        entropy - target_entropy
    ).abs()

    confidence, preferred = probs.max(dim=-1)

    preferred_valid = valid.gather(
        -1,
        preferred.unsqueeze(-1),
    ).squeeze(-1)

    ambiguous = (
        demo_mask & (valid_counts > 1)
    )

    premature = confidence > 0.90

    recovery = torch.zeros_like(
        demo_mask
    )

    recovery_eligible = torch.zeros_like(
        demo_mask
    )

    resurgence = torch.zeros_like(
        demo_mask
    )

    resurgence_eligible = torch.zeros_like(
        demo_mask
    )

    invalid_mass_change = torch.zeros_like(
        valid_mass
    )

    if logits.shape[1] > 1:
        transitions = (
            demo_mask[:, :-1]
            & demo_mask[:, 1:]
        )

        previous_preferred = preferred[:, :-1]

        # Was the previously preferred hypothesis valid,
        # and has the new demonstration invalidated it?
        previous_now_valid = valid[:, 1:].gather(
            -1,
            previous_preferred.unsqueeze(-1),
        ).squeeze(-1)

        disconfirmed = (
            transitions
            & preferred_valid[:, :-1]
            & ~previous_now_valid
        )

        recovery_eligible[:, 1:] = disconfirmed

        # Did the model select a surviving hypothesis
        # after the previous preference was disconfirmed?
        recovery[:, 1:] = preferred_valid[:, 1:]

        # Previously invalid hypotheses should not regain
        # probability under deterministic evidence.
        previously_invalid = (
            ~valid[:, :-1]
            & real_candidates
        )

        old_mass = (
            probs[:, :-1]
            * previously_invalid.float()
        ).sum(dim=-1)

        new_mass = (
            probs[:, 1:]
            * previously_invalid.float()
        ).sum(dim=-1)

        change = new_mass - old_mass

        resurgence_eligible[:, 1:] = (
            transitions
            & previously_invalid.any(dim=-1)
        )

        resurgence[:, 1:] = change > 0.01

        invalid_mass_change[:, 1:] = change

    return {
        "valid_space_mass": (
            valid_mass,
            demo_mask,
        ),
        "kl_divergence": (
            kl,
            demo_mask,
        ),
        "belief_entropy": (
            entropy,
            demo_mask,
        ),
        "target_entropy": (
            target_entropy,
            demo_mask,
        ),
        "entropy_absolute_error": (
            entropy_error,
            demo_mask,
        ),
        "preferred_hypothesis_valid": (
            preferred_valid.float(),
            demo_mask,
        ),
        "premature_commitment_rate": (
            premature.float(),
            ambiguous,
        ),
        "disconfirmation_recovery_rate": (
            recovery.float(),
            recovery_eligible,
        ),
        "invalid_resurgence_rate": (
            resurgence.float(),
            resurgence_eligible,
        ),
        "previously_invalid_mass_change": (
            invalid_mass_change,
            resurgence_eligible,
        ),
    }