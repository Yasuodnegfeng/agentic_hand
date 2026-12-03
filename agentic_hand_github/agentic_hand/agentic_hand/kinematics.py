"""Pure-Python kinematics helpers (no NumPy needed) for Harness palm IK."""

from __future__ import annotations

import math

Vec3 = list[float]
Mat = list[list[float]]


def quat_mul(a: list[float], b: list[float]) -> list[float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def quat_conj(q: list[float]) -> list[float]:
    return [q[0], -q[1], -q[2], -q[3]]


def quat_normalize(q: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in q)) or 1.0
    return [v / n for v in q]


def quat_to_rotmat(q: list[float]) -> Mat:
    w, x, y, z = quat_normalize(q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def rotmat_to_quat(m: Mat) -> list[float]:
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s]
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        q = [(m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s]
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        q = [(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s]
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        q = [(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s]
    return quat_normalize(q)


def quat_error_axis_angle(q_target: list[float], q_current: list[float]) -> Vec3:
    """World-frame rotation vector that rotates q_current onto q_target."""
    qe = quat_mul(quat_normalize(q_target), quat_conj(quat_normalize(q_current)))
    if qe[0] < 0:
        qe = [-v for v in qe]
    vn = math.sqrt(qe[1] ** 2 + qe[2] ** 2 + qe[3] ** 2)
    if vn < 1e-9:
        return [0.0, 0.0, 0.0]
    angle = 2.0 * math.atan2(vn, qe[0])
    return [qe[1] / vn * angle, qe[2] / vn * angle, qe[3] / vn * angle]


def mat_vec(m: Mat, v: list[float]) -> list[float]:
    return [sum(m[i][j] * v[j] for j in range(len(v))) for i in range(len(m))]


def transpose(m: Mat) -> Mat:
    return [list(r) for r in zip(*m)]


def mat_mul(a: Mat, b: Mat) -> Mat:
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def solve_linear(a: Mat, b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(a)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            raise ValueError("Singular matrix in IK solve.")
        m[c], m[piv] = m[piv], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def offset_point_jacobian(jac6: Mat, rot_palm: Mat, offset_local: Vec3) -> Mat:
    """Shift the palm-link Jacobian to a palm-fixed grasp point (v_p = v - [r]x w)."""
    r = mat_vec(rot_palm, offset_local)
    jv, jw = jac6[:3], jac6[3:]
    ncol = len(jac6[0])
    shifted = []
    for i in range(3):
        row = []
        for c in range(ncol):
            w = (jw[0][c], jw[1][c], jw[2][c])
            # (r x w)_i
            cross = (
                r[1] * w[2] - r[2] * w[1],
                r[2] * w[0] - r[0] * w[2],
                r[0] * w[1] - r[1] * w[0],
            )[i]
            # v_p = v + w x r = v - r x w
            row.append(jv[i][c] - cross)
        shifted.append(row)
    return shifted + [list(row) for row in jw]


def dls_step(jac: Mat, err: list[float], damping: float, weights: list[float]) -> list[float]:
    """Damped-least-squares joint step: dq = J^T (J J^T + lambda^2 I)^-1 (W e)."""
    wj = [[jac[i][c] * weights[i] for c in range(len(jac[0]))] for i in range(len(jac))]
    we = [err[i] * weights[i] for i in range(len(err))]
    jjt = mat_mul(wj, transpose(wj))
    for i in range(len(jjt)):
        jjt[i][i] += damping * damping
    y = solve_linear(jjt, we)
    return mat_vec(transpose(wj), y)
