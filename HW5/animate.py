import numpy as np
import plotly.graph_objects as go

from operator_splitting import allen_cahn_setup, conservative_operator_splitting

import argparse
from pathlib import Path
import webbrowser

def plot_allen_cahn(x, y, snapshots):
    frames = [
        go.Frame(
            name=str(i),
            data=[go.Heatmap(z=phi.reshape(len(y), len(x)))],
            layout=go.Layout(title_text=f"Allen-Cahn equation at t = {time:.2f}"),
        )
        for i, (time, phi) in enumerate(snapshots)
    ]
    fig = go.Figure(
        go.Heatmap(
            x=x,
            y=y,
            z=snapshots[0][1].reshape(len(y), len(x)),
            colorscale="plasma",
            zmin=-1,
            zmax=1,
            colorbar=dict(title="Phase")
        ),
        frames=frames,
    )

    fig.update_layout(
        title=f"Allen-Cahn equation at t = {snapshots[0][0]:.2f}",
        width=650,
        height=650,
        xaxis_title="x",
        yaxis_title="y",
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
            dict(label=f"{time:.1f}", method="animate", args=[[str(i)], {
                "frame": {"duration": 0, "redraw": True},
                "transition": {"duration": 0}, "mode": "immediate",
            }])
            for i, (time, _) in enumerate(snapshots)
        ])],
    )

    output = Path(__file__).with_name("allen_cahn_animation.html")
    fig.write_html(str(output), include_plotlyjs=True, auto_open=False)
    print(f"Plot saved to {output}", flush=True)
    if not webbrowser.open(output.resolve().as_uri()):
        print("Open that file in a browser to view the plot.")

def main():
    parser = argparse.ArgumentParser(description="Animate the Allen-Cahn equation.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--N", type=int, default=64, help="Grid size (default: 64).")
    parser.add_argument("--init-cond", default=None, help="Initial condition.")
    args = parser.parse_args()

    t_init = 0
    t_final = 50
    grid_min = 0
    grid_max = 1

    x, y, L, u0, h, epsilon = allen_cahn_setup(
        args.N, grid_min, grid_max, args.seed, args.init_cond
    )

    n_steps = int(np.ceil((t_final - t_init) / (h)))
    dt = (t_final - t_init) / n_steps

    # Include the initial and final states, with at most 101 frames in total.
    snapshot_steps = np.unique(np.linspace(0, n_steps, min(n_steps + 1, 101), dtype=int))
    _, _, snapshots = conservative_operator_splitting(
        u0, L, epsilon, dt, t_init, t_final, snapshot_steps=snapshot_steps
    )
    plot_allen_cahn(x, y, snapshots)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
