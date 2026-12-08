"""Extra energy terms for nedo_cloth beyond the official cloth objective.

* per-face stretching coefficients (painted / per-object materials) using the official `stretching`
* bending with rest angles (pre-shaped garments, crease plasticity)
* Stable Neo-Hookean tetrahedra (official TetEnergy kernel, per-tet Lame parameters)
* sewing springs (zero rest length, like the official StitchEnergy with ratio 0)
* wind / aerodynamic pressure, plasticity and tearing
All terms enter the gradient that NeDO's learned optimizer minimizes.
"""
import warp as wp

from .vendor.energy_kernels import normal_derivative, stretching

wp.set_module_options({"enable_backward": False})


@wp.func
def bending_rest(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, x3: wp.vec3, weight: float, rest: float):
    # Official `bending` with energy 0.5*w*(angle-rest)^2.
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = wp.cross(a, b), wp.cross(c, d), x3 - x2
    al, bl, el = wp.length(first), wp.length(second), wp.length(edge)
    zero = wp.vec3(0.0)
    gi, gj, gk, gl = zero, zero, zero, zero
    angle = float(0.0)
    if al >= 1e-6 and bl >= 1e-6 and el >= 1e-6:
        n1, n2, tangent = first / al, second / bl, edge / el
        cross = wp.cross(n1, n2)
        cosine, sine = wp.dot(n1, n2), wp.dot(tangent, cross)
        angle = wp.atan2(sine, cosine)
        delta = angle - rest
        if delta > 3.14159265:
            delta -= 6.2831853
        if delta < -3.14159265:
            delta += 6.2831853
        scale = weight * delta / (cosine * cosine + sine * sine)
        dc, ds = -sine * scale, cosine * scale
        g1 = normal_derivative(n1, al, dc * n2 + ds * wp.cross(n2, tangent))
        g2 = normal_derivative(n2, bl, dc * n1 + ds * wp.cross(tangent, n1))
        ge = normal_derivative(tangent, el, ds * cross)
        ga, gb, gc, gd = wp.cross(b, g1), wp.cross(g1, a), wp.cross(d, g2), wp.cross(g2, c)
        gi, gj, gk, gl = -ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge
    return angle, gi, gj, gk, gl


@wp.kernel
def elasticity_gradient_v(
    x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], dm: wp.array3d[float], area: wp.array[float],
    mu: wp.array[float], bulk: wp.array[float], slope: wp.array[float], active: wp.array[wp.int32],
    hinges: wp.array2d[wp.int32], hinge_faces: wp.array2d[wp.int32], weight: wp.array[float],
    rest_angle: wp.array[float], gradient: wp.array[wp.vec3],
):
    idx = wp.tid()
    if idx < faces.shape[0]:
        if area[idx] > 0.0 and active[idx] != 0:
            i, j, k = faces[idx, 0], faces[idx, 1], faces[idx, 2]
            _, g1, g2 = stretching(x[j] - x[i], x[k] - x[i],
                                   dm[idx, 0, 0], dm[idx, 1, 0], dm[idx, 0, 1], dm[idx, 1, 1],
                                   area[idx], mu[idx], bulk[idx], slope[idx], False, True)
            wp.atomic_add(gradient, i, -g1 - g2)
            wp.atomic_add(gradient, j, g1)
            wp.atomic_add(gradient, k, g2)
    if idx < hinges.shape[0]:
        if active[hinge_faces[idx, 0]] != 0 and active[hinge_faces[idx, 1]] != 0 and weight[idx] > 0.0:
            h0, h1, h2, h3 = hinges[idx, 0], hinges[idx, 1], hinges[idx, 2], hinges[idx, 3]
            _, gi, gj, gk, gl = bending_rest(x[h0], x[h1], x[h2], x[h3], weight[idx], rest_angle[idx])
            wp.atomic_add(gradient, h0, gi)
            wp.atomic_add(gradient, h1, gj)
            wp.atomic_add(gradient, h2, gk)
            wp.atomic_add(gradient, h3, gl)


@wp.kernel
def tet_gradient(x: wp.array[wp.vec3], tets: wp.array2d[wp.int32], dm_inverse: wp.array[wp.mat33],
                 volume: wp.array[float], mu_a: wp.array[float], lam_a: wp.array[float],
                 gradient: wp.array[wp.vec3]):
    # Official Stable Neo-Hookean gradient (nedo/energy/tet.py) with per-tet Lame parameters.
    t = wp.tid()
    mu, lam = mu_a[t], lam_a[t]
    dm = dm_inverse[t]
    i, j, k, l = tets[t, 0], tets[t, 1], tets[t, 2], tets[t, 3]
    f = wp.matrix_from_cols(x[j] - x[i], x[k] - x[i], x[l] - x[i]) * dm
    f0 = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    f1 = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    f2 = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    c0, c1, c2 = wp.cross(f1, f2), wp.cross(f2, f0), wp.cross(f0, f1)
    pressure = lam * (wp.dot(f0, c0) - 1.0 - mu / lam)
    stress = wp.matrix_from_cols(mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2)
    h = volume[t] * stress * wp.transpose(dm)
    gj = wp.vec3(h[0, 0], h[1, 0], h[2, 0])
    gk = wp.vec3(h[0, 1], h[1, 1], h[2, 1])
    gl = wp.vec3(h[0, 2], h[1, 2], h[2, 2])
    wp.atomic_add(gradient, i, -gj - gk - gl)
    wp.atomic_add(gradient, j, gj)
    wp.atomic_add(gradient, k, gk)
    wp.atomic_add(gradient, l, gl)


@wp.kernel
def sew_gradient(x: wp.array[wp.vec3], pairs: wp.array2d[wp.int32], stiffness: float,
                 gradient: wp.array[wp.vec3]):
    s = wp.tid()
    i, j = pairs[s, 0], pairs[s, 1]
    force = stiffness * (x[i] - x[j])
    wp.atomic_add(gradient, i, force)
    wp.atomic_add(gradient, j, -force)


@wp.kernel
def wind_gradient(x: wp.array[wp.vec3], current: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                  area: wp.array[float], active: wp.array[wp.int32], wind: wp.vec3, drag: float,
                  inv_dt: float, gradient: wp.array[wp.vec3]):
    # Pressure drag on each cloth triangle: f = drag * area * (n . (wind - v)) n, split over corners.
    f = wp.tid()
    if area[f] <= 0.0 or active[f] == 0:
        return
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    nrm = wp.cross(x[j] - x[i], x[k] - x[i])
    ln = wp.length(nrm)
    if ln < 1.0e-12:
        return
    n = nrm / ln
    v = ((x[i] - current[i]) + (x[j] - current[j]) + (x[k] - current[k])) * (inv_dt / 3.0)
    force = drag * area[f] * wp.dot(n, wind - v) * n / 3.0
    wp.atomic_sub(gradient, i, force)
    wp.atomic_sub(gradient, j, force)
    wp.atomic_sub(gradient, k, force)


@wp.kernel
def tear_faces(x: wp.array[wp.vec3], rest: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
               area: wp.array[float], tearable: wp.array[wp.int32], threshold: float, frame: int,
               active: wp.array[wp.int32], torn_frame: wp.array[wp.int32]):
    f = wp.tid()
    if active[f] == 0 or area[f] <= 0.0 or tearable[f] == 0:
        return
    worst = float(0.0)
    for e in range(3):
        a = faces[f, e]
        b = faces[f, (e + 1) % 3]
        r = wp.length(rest[b] - rest[a])
        if r > 0.0:
            worst = wp.max(worst, wp.length(x[b] - x[a]) / r)
    if worst > threshold:
        active[f] = 0
        torn_frame[f] = frame


@wp.kernel
def plastic_faces(x: wp.array[wp.vec3], faces: wp.array2d[wp.int32], area: wp.array[float],
                  dm: wp.array3d[float], dm_inv: wp.array3d[float], yield_strain: float, rate: float):
    # Blend the rest shape toward the current in-plane shape where strain exceeds the yield.
    f = wp.tid()
    if area[f] <= 0.0:
        return
    i, j, k = faces[f, 0], faces[f, 1], faces[f, 2]
    e1, e2 = x[j] - x[i], x[k] - x[i]
    l1 = wp.length(e1)
    c = wp.cross(e1, e2)
    lc = wp.length(c)
    if l1 < 1.0e-9 or lc < 1.0e-12:
        return
    b0 = e1 / l1
    b1 = wp.normalize(wp.cross(c / lc, b0))
    cur = wp.mat22(wp.dot(b0, e1), wp.dot(b0, e2), wp.dot(b1, e1), wp.dot(b1, e2))
    inv = wp.mat22(dm_inv[f, 0, 0], dm_inv[f, 0, 1], dm_inv[f, 1, 0], dm_inv[f, 1, 1])
    F = cur * inv
    C = wp.transpose(F) * F
    strain = wp.sqrt((C[0, 0] - 1.0) * (C[0, 0] - 1.0) + (C[1, 1] - 1.0) * (C[1, 1] - 1.0) + 2.0 * C[0, 1] * C[0, 1])
    if strain <= yield_strain:
        return
    t = rate * (1.0 - yield_strain / strain)
    old = wp.mat22(dm[f, 0, 0], dm[f, 0, 1], dm[f, 1, 0], dm[f, 1, 1])
    # current shape expressed in the rest frame: R^T cur, with polar-free approximation (keep orientation via QR)
    new = old + t * (cur - old)
    det = new[0, 0] * new[1, 1] - new[0, 1] * new[1, 0]
    if wp.abs(det) < 1.0e-14:
        return
    ni = wp.inverse(new)
    dm[f, 0, 0] = new[0, 0]
    dm[f, 0, 1] = new[0, 1]
    dm[f, 1, 0] = new[1, 0]
    dm[f, 1, 1] = new[1, 1]
    dm_inv[f, 0, 0] = ni[0, 0]
    dm_inv[f, 0, 1] = ni[0, 1]
    dm_inv[f, 1, 0] = ni[1, 0]
    dm_inv[f, 1, 1] = ni[1, 1]


@wp.kernel
def plastic_hinges(x: wp.array[wp.vec3], hinges: wp.array2d[wp.int32], rest_angle: wp.array[float],
                   yield_angle: float, rate: float):
    h = wp.tid()
    angle, _a, _b, _c, _d = bending_rest(x[hinges[h, 0]], x[hinges[h, 1]], x[hinges[h, 2]], x[hinges[h, 3]],
                                         0.0, rest_angle[h])
    delta = angle - rest_angle[h]
    if wp.abs(delta) > yield_angle:
        excess = delta - wp.sign(delta) * yield_angle
        rest_angle[h] = rest_angle[h] + rate * excess
