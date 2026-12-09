"""Convert native model actions to LIBERO OSC controller commands."""
def rot6d_to_quat_xyzw(r6d):
    """Convert 6D rotation (first two columns of R) to xyzw quaternion.

    Uses Gram-Schmidt orthonormalization to recover the rotation matrix,
    then Shepperd's method to extract a unit quaternion.
    """
    import numpy as np
    a1, a2 = r6d[:3], r6d[3:6]
    b1 = a1 / max(float(np.linalg.norm(a1)), 1e-8)
    b2 = a2 - float(np.dot(b1, a2)) * b1
    b2 = b2 / max(float(np.linalg.norm(b2)), 1e-8)
    b3 = np.cross(b1, b2)
    # Columns of the rotation matrix: R[:, i] = bi
    R = np.stack([b1, b2, b3], axis=1)  # (3, 3)

    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w], dtype=np.float32)

def quat_xyzw_to_axis_angle(quat):
    """Convert an xyzw quaternion to a 3-D axis-angle (rotation vector ``axis * angle``).

    Matches the robosuite ``quat2axisangle`` convention: feeding the result
    back through ``axisangle2quat`` reproduces the same orientation. The
    hemisphere is
    normalized (``w >= 0``) so the returned vector is the minimal rotation
    (``|angle| <= pi``); both hemispheres map to the same physical rotation.
    """
    import numpy as np
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    if q.shape[0] != 4:
        raise ValueError(f"quat must be 4-D xyzw, got shape {q.shape}")
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.zeros(3, dtype=np.float32)
    q = q / n
    if q[3] < 0.0:  # shortest-path hemisphere: angle in [0, pi]
        q = -q
    v = q[:3]
    vn = np.linalg.norm(v)
    if vn < 1e-8:  # identity rotation
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * np.arctan2(vn, q[3])
    return ((v / vn) * angle).astype(np.float32)


def convert_action(action, interface):
    import numpy as np

    if interface == "osc":
        value = np.asarray(action, dtype=float)
        if value.shape != (7,) or not np.isfinite(value).all():
            raise ValueError("expected a finite native 7D action")
        return value.tolist()
    value = np.asarray(action, dtype=np.float32)
    if value.shape != (10,) or not np.isfinite(value).all():
        raise ValueError("expected a finite native EEF10 action")
    if interface == "rot6d-step":
        quaternion = rot6d_to_quat_xyzw(np.asarray(value[3:9], dtype=np.float64))
        rotation = quat_xyzw_to_axis_angle(quaternion)
        gripper = np.array([float(np.clip(-float(value[9]), -1.0, 1.0))], dtype=np.float32)
        return np.concatenate((np.clip(value[:3], -1, 1), np.clip(rotation, -1, 1), gripper)).astype(np.float32).tolist()
    if interface != "rot6d":
        raise ValueError("unknown unified LIBERO action interface")
    from scipy.spatial.transform import Rotation

    columns = value[3:9].reshape(-1, 6)
    matrix = np.stack((columns[:, :3], columns[:, 3:], np.cross(columns[:, :3], columns[:, 3:], axis=-1)), axis=-1)
    u, _, vt = np.linalg.svd(matrix)
    normalized = u @ vt
    reflected = np.linalg.det(normalized) < 0
    if np.any(reflected):
        u = u.copy()
        u[reflected, :, -1] *= -1
        normalized[reflected] = u[reflected] @ vt[reflected]
    rotation = Rotation.from_matrix(normalized.astype(np.float32).reshape(3, 3)).as_rotvec()
    native = np.concatenate((value[:3], rotation, value[9:])).tolist()
    native[-1] = max(-1.0, min(1.0, native[-1] * 2.0 - 1.0)) * -1.0
    return native
