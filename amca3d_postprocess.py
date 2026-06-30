import numpy as np
import torch


def recover_grain_ids(occupancy_prob, boundary_prob, occupancy_thr=0.5, boundary_thr=0.5):
    """
    Recover grain IDs using Strategy A logic:
    interior = occupancy AND (not boundary), then connected components in 3D.
    """
    occ = occupancy_prob > occupancy_thr
    bnd = boundary_prob > boundary_thr
    interior = np.logical_and(occ, np.logical_not(bnd))

    try:
        # scipy is optional; fallback below if unavailable.
        from scipy import ndimage

        structure = np.ones((3, 3, 3), dtype=np.int8)
        labeled, _ = ndimage.label(interior, structure=structure)
        return labeled.astype(np.int32)
    except Exception:
        # Fallback: no component split, keeps a single foreground instance.
        return interior.astype(np.int32)


def aggregate_quaternion_per_grain(quat_pred, grain_id):
    """
    Enforce piecewise-constant orientation by assigning one quaternion per grain.

    quat_pred: torch tensor [4, D, H, W]
    grain_id: torch tensor [D, H, W] or ndarray
    """
    if isinstance(grain_id, np.ndarray):
        grain_id = torch.from_numpy(grain_id)
    grain_id = grain_id.to(quat_pred.device)

    out = quat_pred.clone()
    unique_ids = torch.unique(grain_id)

    for gid in unique_ids:
        if gid.item() <= 0:
            continue
        mask = grain_id == gid
        if not torch.any(mask):
            continue

        q = quat_pred[:, mask]  # [4, N]
        # Align signs to first voxel quaternion to avoid cancellation.
        ref = q[:, 0:1]
        signs = torch.sign(torch.sum(q * ref, dim=0, keepdim=True))
        signs[signs == 0] = 1.0
        q_aligned = q * signs

        q_mean = q_aligned.mean(dim=1)
        q_mean = q_mean / torch.linalg.norm(q_mean).clamp_min(1e-8)
        out[:, mask] = q_mean[:, None]

    return out
