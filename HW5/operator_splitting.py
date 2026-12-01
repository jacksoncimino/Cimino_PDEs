import numpy as np
from scipy.sparse.linalg import factorized
import scipy.sparse as sp

def allen_cahn_setup(N, min, max, seed, init_condition = None):
    """Set up allen-cahn equation"""

    h = (max - min) / (N-1)
    epsilon = h

    x = np.linspace(min, max, N)
    y = np.linspace(min, max, N)

    D = sp.diags([1 , -2 , 1], [ -1 , 0 , 1], shape = (N, N), format='lil', dtype=None)

    # boundary conditions
    D[0, 1] = 2
    D[-1, -2] = 2

    D = D.tocsr() / h**2

    # 2D Laplacian : L = I_y (x) Dx + Dy (x) I_x
    I = sp.eye(N, format='csr')
    L = sp.kron(I, D) + sp.kron(D, I)
    L = L.tocsr()
    
    # random initial condition
    rng = np.random.default_rng(seed)

    match init_condition:
        case "bipolar":
            u0 = np.array([1 if i > 0 else -1 for i in rng.standard_normal(N*N)])
        case "unscaled":
            u0 = rng.standard_normal(N*N) / 3
            u0 = u0 - np.mean(u0)
        case _:
            u0 = epsilon * rng.standard_normal(N*N)
            u0 = u0 - np.mean(u0)

    return x, y, L, u0, h, epsilon

def phi_ODE(t, phi_0):
    return phi_0 / np.sqrt(phi_0**2 + (1 - phi_0**2) * np.exp(-2*t))

def operator_splitting(u0, L, epsilon, dt, t_init, t_max):
    phi = u0.copy()
    n_steps = round((t_max - t_init) / dt)
    I = sp.eye(L.shape[0], format='csr')
    A = I - dt * (epsilon**2) * L
    solve = factorized(A.tocsc())

    # store all masses
    mass = np.zeros(n_steps + 1)
    mass[0] = np.sum(phi)
    
    for i in range(n_steps):
        phi_star = solve(phi)
        phi = phi_ODE(dt, phi_star)

        mass[i+1] = np.sum(phi)

    return phi, mass

def F(phi):
    return (phi**2 -1)**2 / 4

def conservative_operator_splitting(u0, L, epsilon, dt, t_init, t_max, snapshot_steps=None):
    phi = u0.copy()
    n_steps = round((t_max - t_init) / dt)
    I = sp.eye(L.shape[0], format='csr')
    A = I - dt * (epsilon**2) * L
    solve = factorized(A.tocsc())

    mass_0 = np.sum(u0)

    # store all masses
    mass = np.zeros(n_steps + 1)
    mass[0] = mass_0
    snapshot_steps = set(snapshot_steps) if snapshot_steps is not None else None
    snapshots = [(t_init, phi.copy())] if snapshot_steps is not None and 0 in snapshot_steps else []
    
    for i in range(n_steps):
        phi_star = solve(phi)
        phi_star2 = phi_ODE(dt, phi_star)

        sqrtF = np.sqrt(F(phi_star2))
        beta = (mass_0 - np.sum(phi_star2)) / (dt * np.sum(sqrtF))

        phi = dt * beta * sqrtF + phi_star2
        mass[i+1] = np.sum(phi)
        if snapshot_steps is not None and i + 1 in snapshot_steps:
            snapshots.append((t_init + (i + 1) * dt, phi.copy()))

    if snapshot_steps is not None:
        return phi, mass, snapshots
    return phi, mass