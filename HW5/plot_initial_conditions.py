# Plotting script generated using Codex

from pathlib import Path
import webbrowser

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from operator_splitting import allen_cahn_setup, conservative_operator_splitting


def main():
    conditions = [(None, "Default (scaled)"), ("bipolar", "Bipolar"), ("unscaled", "Unscaled")]
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=[f"{label}: t = {time}" for time in (0, 50) for _, label in conditions],
    )

    for column, (condition, _) in enumerate(conditions, start=1):
        x, y, L, u0, h, epsilon = allen_cahn_setup(64, 0, 1, 2, condition)
        n_steps = int(np.ceil(50 / h))
        solution, _ = conservative_operator_splitting(
            u0, L, epsilon, 50 / n_steps, 0, 50
        )
        for row, values in enumerate((u0, solution), start=1):
            fig.add_trace(
                go.Heatmap(x=x, y=y, z=values.reshape(len(y), len(x)), coloraxis="coloraxis"),
                row=row, col=column,
            )
            axis_number = (row - 1) * 3 + column
            fig.update_xaxes(title_text="x", row=row, col=column)
            fig.update_yaxes(title_text="y", row=row, col=column,
                             scaleanchor=f"x{axis_number}" if axis_number > 1 else "x")

    fig.update_layout(
        title="Allen-Cahn solutions (seed 0, N = 64)", width=1350, height=900,
        coloraxis=dict(colorscale="plasma", cmin=-1, cmax=1, colorbar=dict(title="Phase")),
    )
    output = Path(__file__).with_name("initial_conditions.html")
    fig.write_html(str(output), include_plotlyjs=True, auto_open=False)
    print(f"Plot saved to {output}", flush=True)
    if not webbrowser.open(output.resolve().as_uri()):
        print("Open that file in a browser to view the plot.")


if __name__ == "__main__":
    main()
