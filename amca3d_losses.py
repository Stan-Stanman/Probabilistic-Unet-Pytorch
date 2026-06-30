import torch
import torch.nn as nn


def normalize_quaternion(quat_raw, eps=1e-8):
    norm = torch.linalg.norm(quat_raw, dim=1, keepdim=True).clamp_min(eps)
    return quat_raw / norm


def quaternion_sign_invariant_loss(quat_pred, quat_target, valid_mask=None):
    """
    Per-voxel sign-invariant quaternion loss: 1 - |dot(q_pred, q_target)|.
    """
    dots = torch.sum(quat_pred * quat_target, dim=1, keepdim=True).abs()
    loss = 1.0 - dots
    if valid_mask is not None:
        denom = valid_mask.sum().clamp_min(1.0)
        return (loss * valid_mask).sum() / denom
    return loss.mean()


def intra_grain_consistency_loss(quat_pred, grain_id, valid_mask=None):
    """
    Encourages piecewise-constant orientation inside each grain by comparing
    neighboring voxels that share the same grain ID.
    """
    total = quat_pred.new_tensor(0.0)
    count = quat_pred.new_tensor(0.0)

    # Build neighbors along D/H/W axes.
    shifts = [(2, 1), (3, 1), (4, 1)]
    for dim, step in shifts:
        q_a = quat_pred.narrow(dim, 0, quat_pred.shape[dim] - step)
        q_b = quat_pred.narrow(dim, step, quat_pred.shape[dim] - step)

        g_a = grain_id.narrow(dim - 1, 0, grain_id.shape[dim - 1] - step)
        g_b = grain_id.narrow(dim - 1, step, grain_id.shape[dim - 1] - step)
        same_grain = (g_a == g_b).float().unsqueeze(1)

        pair_mask = same_grain
        if valid_mask is not None:
            m_a = valid_mask.narrow(dim, 0, valid_mask.shape[dim] - step)
            m_b = valid_mask.narrow(dim, step, valid_mask.shape[dim] - step)
            pair_mask = pair_mask * m_a * m_b

        dots = torch.sum(q_a * q_b, dim=1, keepdim=True).abs()
        pair_loss = (1.0 - dots) * pair_mask
        total = total + pair_loss.sum()
        count = count + pair_mask.sum()

    return total / count.clamp_min(1.0)


class StrategyALoss(nn.Module):
    """Weighted loss bundle for AMCA3D Strategy A."""

    def __init__(
        self,
        lambda_occ=1.0,
        lambda_boundary=1.0,
        lambda_quat=1.0,
        lambda_const=0.0,
        use_occupancy=True,
    ):
        super(StrategyALoss, self).__init__()
        self.lambda_occ = lambda_occ
        self.lambda_boundary = lambda_boundary
        self.lambda_quat = lambda_quat
        self.lambda_const = lambda_const
        self.use_occupancy = use_occupancy
        self.bce = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(self, outputs, targets):
        losses = {}

        if self.use_occupancy:
            losses["occ"] = self.bce(outputs["occupancy_logits"], targets["occupancy"])
        else:
            losses["occ"] = outputs["boundary_logits"].new_tensor(0.0)

        losses["boundary"] = self.bce(outputs["boundary_logits"], targets["boundary"])

        quat_pred = normalize_quaternion(outputs["quat_raw"])
        losses["quat"] = quaternion_sign_invariant_loss(quat_pred, targets["quat"], valid_mask=targets.get("valid"))

        if self.lambda_const > 0.0 and "grain_id" in targets:
            losses["const"] = intra_grain_consistency_loss(
                quat_pred,
                targets["grain_id"],
                valid_mask=targets.get("valid"),
            )
        else:
            losses["const"] = outputs["boundary_logits"].new_tensor(0.0)

        total = (
            self.lambda_occ * losses["occ"]
            + self.lambda_boundary * losses["boundary"]
            + self.lambda_quat * losses["quat"]
            + self.lambda_const * losses["const"]
        )

        losses["total_reconstruction"] = total
        losses["quat_pred"] = quat_pred
        return losses
