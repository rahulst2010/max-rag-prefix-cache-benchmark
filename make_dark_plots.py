from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#0B0F17"
PANEL = "#111827"
BORDER = "#243044"
GRID = "#1E293B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
ACCENT = "#34D399"      # Cache ON / warm page
BASELINE = "#64748B"    # Cache OFF / rare match
WARN = "#F59E0B"        # Timestamp-stripped / boundary match
BLUE = "#38BDF8"        # Secondary accent

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "savefig.facecolor": BG,
    "savefig.edgecolor": BG,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.35,
})

layouts = ["similarity", "chronological", "canonical", "canonical_no_ts"]
ttft_on = np.array([1.17, 1.17, 1.18, 0.78])
ttft_off = np.array([1.45, 1.48, 1.47, 1.00])
hit_rate = np.array([23.9, 25.0, 26.9, 31.1])
cached_tok = np.array([141, 147, 158, 139])
prompt_tok = np.array([589, 588, 587, 445])

def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.grid(axis=grid_axis)
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)
    ax.tick_params(axis="both", pad=7)

def add_footer(fig, note, y=-0.10):
    fig.text(
        0.01, y,
        f"MAX 26.8.0 · Qwen2.5-0.5B-Instruct · M2 8GB · page=128   |   {note}",
        fontsize=8.5, color=MUTED, family="monospace"
    )

# 1. Median TTFT (Cache OFF vs ON)
fig, ax = plt.subplots(figsize=(12.2, 6.8))
x = np.arange(len(layouts)) * 1.12
w = 0.36

bars_off = ax.bar(x - w/2 - 0.02, ttft_off, width=w, label="Cache OFF (--no-enable-prefix-caching)", color=BASELINE)
bars_on = ax.bar(x + w/2 + 0.02, ttft_on, width=w, label="Cache ON (prefix caching)", color=ACCENT)

for b in bars_off:
    ax.text(
        b.get_x() + b.get_width()/2, b.get_height() + 0.05,
        f"{b.get_height():.2f}s",
        ha="center", va="bottom", fontsize=9.8, color=MUTED, fontweight="bold"
    )

for b, off in zip(bars_on, ttft_off):
    pct = (off - b.get_height()) / off * 100
    ax.text(
        b.get_x() + b.get_width()/2, b.get_height() + 0.05,
        f"{b.get_height():.2f}s\n(-{pct:.0f}%)",
        ha="center", va="bottom", fontsize=9.2, color=ACCENT, fontweight="bold"
    )

ax.set_title("Median TTFT Across RAG Prompt Layouts", loc="left", pad=54)
ax.set_ylabel("Median TTFT (seconds)", labelpad=12)
ax.set_xticks(x)
ax.set_xticklabels(layouts)
ax.set_ylim(0, 1.92)
style_axes(ax, "y")

leg = ax.legend(
    frameon=True, facecolor=PANEL, edgecolor=BORDER,
    loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=2, columnspacing=1.8
)
for t in leg.get_texts():
    t.set_color(TEXT)

# Point at the top edge of the green bar (0.78), to the right of the text label
ax.annotate(
    "No timestamps: ~24% fewer tokens, ~33% lower TTFT vs. baseline",
    xy=(x[3] + w/2 + 0.16, 0.78),
    xytext=(x[1] + 0.35, 1.74),
    arrowprops=dict(
        arrowstyle="->", color=WARN, lw=1.6,
        connectionstyle="arc3,rad=-0.18", shrinkA=4, shrinkB=4
    ),
    fontsize=9.5, color=WARN, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.45", facecolor=BG, edgecolor=WARN, lw=1.0)
)

add_footer(fig, "rahulst2010/max-rag-prefix-cache-benchmark", y=-0.12)
fig.savefig(OUT_DIR / "ttft_p50.png")
plt.close(fig)

# 2. Cache Hit Rate (%) vs Cached Tokens / Request
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.0), gridspec_kw={"wspace": 0.58})

colors_rev = [WARN, ACCENT, "#2DD4BF", BLUE]
y_labels = layouts[::-1]

b1 = ax1.barh(y_labels, hit_rate[::-1], color=colors_rev, height=0.52)
for bar in b1:
    v = bar.get_width()
    ax1.text(v + 1.1, bar.get_y() + bar.get_height()/2, f"{v:.1f}%",
             va="center", fontsize=9.8, color=TEXT, fontweight="bold")
ax1.set_title("Cache Hit Rate (%)", loc="left", pad=16)
ax1.set_xlabel("Share of prompt tokens served from cache", labelpad=10)
ax1.set_xlim(0, 40)
style_axes(ax1, "x")

b2 = ax2.barh(y_labels, cached_tok[::-1], color=colors_rev, height=0.52)
for bar, pt in zip(b2, prompt_tok[::-1]):
    v = bar.get_width()
    ax2.text(v + 5, bar.get_y() + bar.get_height()/2, f"{int(v)} / {pt} tok",
             va="center", fontsize=9.8, color=TEXT, fontweight="bold")
ax2.set_title("Cached Tokens / Request", loc="left", pad=16)
ax2.set_xlabel("Absolute reused tokens (avoids hit-rate trap)", labelpad=10)
ax2.set_xlim(0, 250)
style_axes(ax2, "x")

add_footer(fig, "Higher hit % on canonical_no_ts still reuses fewer tokens than canonical", y=-0.14)
fig.savefig(OUT_DIR / "hit_rate.png")
plt.close(fig)

# 3. 128-Token KV Page Alignment Diagram
fig, ax = plt.subplots(figsize=(12.8, 5.2))
ax.set_xlim(-6, 402)
ax.set_ylim(0, 4.1)
ax.axis("off")

pages = [
    (0, 128, "Page 1 (0–127)", "Run label + fixed instructions", "ALWAYS WARM", ACCENT),
    (134, 128, "Page 2 (128–255)", "Remaining instructions | Tweet start", "EXACT SLOT MATCH", WARN),
    (268, 128, "Page 3 (256–383)", "Remaining tweets + question", "RARE MATCH", BASELINE),
]

ax.text(0, 3.68, "PagedAttention Reuse Depends on Exact Page Boundaries (128 Tokens)",
        fontsize=14.5, fontweight="bold", color=TEXT)

for i, (start, width, title, desc, badge, color) in enumerate(pages):
    rect = plt.Rectangle((start, 1.50), width, 1.55,
                         facecolor=PANEL, edgecolor=color, linewidth=1.8)
    ax.add_patch(rect)
    cx = start + width / 2
    ax.text(cx, 2.58, title, ha="center", va="center",
            fontsize=10.8, fontweight="bold", color=TEXT, family="monospace")
    ax.text(cx, 1.98, desc, ha="center", va="center",
            fontsize=9.0, color=MUTED)

    pill = plt.Rectangle((start + 12, 0.52), width - 24, 0.56,
                         facecolor=BG, edgecolor=color, linewidth=1.1)
    ax.add_patch(pill)
    ax.text(cx, 0.80, badge, ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=color, family="monospace")

    if i > 0:
        divider_x = start - 3
        ax.plot([divider_x, divider_x], [0.45, 3.12], color=BORDER, linestyle=":", linewidth=1.3)

add_footer(fig, "Prefix hits past Page 1 require identical token alignment through the end of Page 2", y=-0.08)
fig.savefig(OUT_DIR / "kv_page_layout.png")
plt.close(fig)

print("Saved:", [str(p) for p in sorted(OUT_DIR.glob("*.png"))])