from pathlib import Path
import webbrowser
import argparse

import numpy as np
import plotly.graph_objects as go

from q_stepper import time_stepper

# generate animation of the particle interacting with the potential.
# usage: python .\tunneling_animation.py --a a --V0 V0

# animation generated using codex
def gen_animation(x, psi, dt=0.005, t_init=0, a=1):
    """Build a density heatmap from wavefunctions stored one per time step."""
    steps = np.linspace(0, len(psi) - 1, min(len(psi), 101), dtype=int)
    times = t_init + steps * dt
    y = np.linspace(-5, 5, 200)
    profile = np.exp(-y**2 / (2 * 1.5**2))
    density = np.abs(np.asarray(psi)[steps])**2
    vmax = profile.max() * density.max()

    frames = [
        go.Frame(
            name=str(i),
            data=[go.Heatmap(z=np.outer(profile, row).astype(np.float32))],
            layout=go.Layout(title_text=f"Probability density at t = {time:.3f}"),
        )
        for i, (time, row) in enumerate(zip(times, density))
    ]
    fig = go.Figure(
        go.Heatmap(
            x=x, y=y, z=frames[0].data[0].z,
            colorscale="hot", zmin=0, zmax=vmax,
            colorbar=dict(title="$|ψ|² (visualized)"),
        ),
        frames=frames,
    )
    fig.add_vrect(x0=-a/2, x1=a/2, fillcolor="white", opacity=0.15, line_width=0)
    fig.update_layout(
        title=frames[0].layout.title.text,
        width=1200, height=400,
        xaxis_title="x",
        yaxis=dict(title="y", scaleanchor="x", constrain="domain"),
        updatemenus=[dict(type="buttons", buttons=[
            dict(label="Play", method="animate", args=[None, {
                "frame": {"duration": 100, "redraw": True},
                "transition": {"duration": 0}, "fromcurrent": True,
            }]),
            dict(label="Pause", method="animate", args=[[None], {
                "frame": {"duration": 0, "redraw": False},
                "transition": {"duration": 0}, "mode": "immediate",
            }]),
        ])],
        sliders=[dict(active=0, currentvalue={"prefix": "Time: "}, steps=[
            dict(label=f"{time:.3f}", method="animate", args=[[str(i)], {
                "frame": {"duration": 0, "redraw": True},
                "transition": {"duration": 0}, "mode": "immediate",
            }])
            for i, time in enumerate(times)
        ])],
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description="Animate the Allen-Cahn equation.")
    parser.add_argument("--a", type=int, default=1, help="Width of potential (default: 1).")
    parser.add_argument("--V0", type=float, default=4, help="Potential value (default: 65.")
    args = parser.parse_args()

    solver = time_stepper(
        N=1201,
        min=-30,
        max=30,
        a=args.a,
        V0=args.V0,
        x0=-12,
        sigma=1.5,
        k0=3
    )

    dt = 0.005
    psi_hist = solver.time_step(
        dt=dt,
        t_init=0,
        t_max=8,
        method="crank_nicolson",
        animate=True
    )

    x = solver.getGrid()

    fig = gen_animation(x, psi_hist, dt=dt, a=args.a)
    output = Path(__file__).with_name("tunneling_animation.html")
    fig.write_html(output, include_plotlyjs=True, auto_play=False)
    print(f"Plot saved to {output}", flush=True)
    if not webbrowser.open(output.resolve().as_uri()):
        print("Open that file in a browser to view the plot.")


if __name__ == "__main__":
    main()
