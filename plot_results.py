"""Plot a local CPU experiment without loading the model."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(results):
    rows = results["medians"]
    if "variant" in rows[0]:
        group = "variant"
        title = "CPU inference with precomputed output weights"
        session = results["sessions"][0]
        fixed = f"{session['threads']} threads  /  {results['traces'][0]['prompt_tokens']} input tokens"
        model = session["model"]
        labels = [r["variant"].capitalize() for r in rows]
        repeats = rows[0]["requests"]
    elif "threads" in rows[0]:
        group = "threads"
        title = "CPU inference by thread count"
        fixed = f"{results['traces'][0]['prompt_tokens']} input tokens"
        model = results["sessions"][0]["model"]
        labels = [f"{r['threads']} thread" + ("s" if r["threads"] != 1 else "") for r in rows]
        repeats = rows[0]["requests"]
    else:
        group = "prompt_tokens"
        title = "CPU inference by prompt length"
        fixed = f"{results['threads']} threads"
        model = results["model"]
        labels = [f"{r['prompt_tokens']} input\ntokens" for r in rows]
        repeats = results["repetitions_per_length"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3 if len(rows) == 2 else 6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.69, bottom=0.23, wspace=0.30)
    ink = "#172c41"
    fig.text(0.04, 0.89, title, fontsize=19, weight="bold", color=ink)
    precision = "INT8 base" if group == "variant" else "INT8"
    fig.text(0.04, 0.80,
             f"{model.split('/')[-1]}  /  {precision}  /  {fixed}  /  "
             f"{results['output_tokens']} output tokens  /  tokenization excluded",
             color="#476077", fontsize=11)
    panels = [
        ("ttft_ms", "Time to first token", "Milliseconds  (lower is faster)"),
        ("decode_tokens_per_s", "Decode speed", "Tokens per second  (higher is faster)"),
    ]
    for ax, (key, title, xlabel) in zip(axes, panels):
        largest = max(t["metrics"][key] for t in results["traces"])
        positions = range(len(rows) - 1, -1, -1)
        ax.set(xlim=(0, largest * 1.12), ylim=(-0.45, len(rows) - 0.35))
        ax.set_yticks(positions, labels)
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=10)
        ax.set_xlabel(xlabel, color=ink, labelpad=7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#476077", pad=6)
        ax.grid(axis="x", color="#e3eaf1")
        for y, row, color in zip(positions, rows, ["#1264a3", "#008674", "#7843a5", "#bf5a19"]):
            values = [t["metrics"][key] for t in results["traces"]
                      if t[group] == row[group]]
            ax.hlines(y, min(values), max(values), color=color, alpha=0.35)
            ax.scatter(values, [y] * len(values), s=45, color=color, alpha=0.45, zorder=3)
            ax.vlines(row[key], y - 0.16, y + 0.16, color=ink, linewidth=3, zorder=4)
            ax.text(row[key], y + 0.25, f"{row[key]:.2f}", ha="center", color=ink, weight="bold")
    fig.text(0.04, 0.045, f"Dots show measured requests ({repeats} per setting). "
             "Dark ticks mark medians.", color="#476077")
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results.json from a CPU experiment")
    path = parser.parse_args().results
    figure = plot(json.loads(path.read_text(encoding="utf-8")))
    output = path.with_name("comparison.png")
    figure.savefig(output, dpi=150)
    print("Saved", output)
