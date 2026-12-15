import numpy as np
from scipy.sparse.linalg import spsolve
import scipy.sparse as sp
import matplotlib.pyplot as plt
from scipy.sparse.linalg import factorized
from scipy.integrate import solve_ivp
import plotly.graph_objects as go


# Time stepping methods to solve 1D particle quantum tunneling
class time_stepper():
    def __init__(self, N, min, max, a, V0, x0, sigma, k0):
        """Solve u_t = u_xx + u_yy + f with Dirichlet boundary conditions."""
        if N < 3:
            raise ValueError("N must each be at least 3.")

        h = (max - min) / (N-1)

        x = np.linspace(min, max, N)

        # Interior grid points
        xi = x[1:-1]

        n = N - 2

        D = sp.diags([1 , -2 , 1], [ -1 , 0 , 1], shape = (n, n), dtype=complex) / h**2

        V = np.where(np.abs(xi) <= a/2, V0, 0)
        H = -0.5 * D + sp.diags(V, dtype=complex)
        
        # Initial condition from exact solution
        psi0 = (2*np.pi*sigma**2)**(-0.25) * \
                np.exp(-(xi-x0)**2 / (4*sigma**2) + 1j*k0*xi)

        psi0 /= np.sqrt(h * np.sum(np.abs(psi0)**2))

        self.x = xi
        self.H = H
        self.psi0 = psi0
        self.h = h

    def getGrid(self):
        return self.x

    def getH(self):
        return self.h

    def _forward_euler(self, dt, t_init, t_max, animate):
        psi = self.psi0.copy()
        t_vals = np.arange(t_init, t_max, dt)
        I = sp.eye(self.H.shape[0], format='csr')
        A = (I - 1j*dt * self.H)

        if (animate):
            psi_hist = np.zeros((len(t_vals) + 1, len(psi)), dtype=complex)
            psi_hist[0] = psi

        for n in range(len(t_vals)):
            psi = A @ psi
            if (animate):
                psi_hist[n+1] = psi

        if (animate):
            return psi_hist

        return psi

    def _backward_euler(self, dt, t_init, t_max, animate):
        psi = self.psi0.copy()
        t_vals = np.arange(t_init+dt, t_max + dt/2, dt)

        I = sp.eye(self.H.shape[0], format='csr')
        A = I + 1j * dt * self.H
        solve = factorized(A.tocsc())

        if (animate):
            psi_hist = np.zeros((len(t_vals) + 1, len(psi)), dtype=complex)
            psi_hist[0] = psi
        
        for n in range(len(t_vals)):
            psi = solve(psi)

            if (animate):
                psi_hist[n+1] = psi

        if (animate):
            return psi_hist

        return psi

    def _crank_nicolson(self, dt, t_init, t_max, animate):
        psi = self.psi0.copy()
        t_vals = np.arange(t_init+dt, t_max + dt/2, dt)

        I = sp.eye(self.H.shape[0], format='csr')
        A = I + 1j * (dt / 2) * self.H
        solve = factorized(A.tocsc())

        B = I - 1j * (dt/2) * self.H

        if (animate):
            psi_hist = np.zeros((len(t_vals) + 1, len(psi)), dtype=complex)
            psi_hist[0] = psi
        
        
        for n in range(len(t_vals)):
            b = B @ psi
            psi = solve(b)

            if (animate):
                psi_hist[n+1] = psi

        if (animate):
            return psi_hist

        return psi

    # Single function that can call any of the other functions based on a defined method
    def time_step(self, dt, t_init, t_max, method, animate=False):
        methods = {
            "forward_euler": self._forward_euler,
            "backward_euler": self._backward_euler,
            "crank_nicolson": self._crank_nicolson,
        }

        if method not in methods:
            raise ValueError(f"Unknown method '{method}'. Choose from {list(methods)}")

        return methods[method](dt, t_init, t_max, animate)

def relative_error(numerical, exact):
    """Compute the relative error between an approximate and exact value."""
    return np.linalg.norm(numerical - exact) / np.linalg.norm(exact)