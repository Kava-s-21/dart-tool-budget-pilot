"""Draws Figure 1 (executed pilot pipeline). Usage: python code/make_pipeline_figure.py results"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

dest = Path(sys.argv[1] if len(sys.argv) > 1 else 'results')
steps = [("Image +\nquestion", ""),
         ("3 prompt variants\nof one model\n(Qwen2.5-VL-3B)", "initial answers"),
         ("If answers differ,\nrank tools:\nOCR / YOLO /\ncolor", "recruiter"),
         ("Apply tool\nbudget:\n0 / 1 / 2 / all", "5 conditions"),
         ("Qwen judge:\nshort final\nanswer", "scored vs. 10 refs")]
fig, ax = plt.subplots(figsize=(6.6, 1.35)); ax.axis('off'); ax.set_xlim(-1, 102); ax.set_ylim(0, 22)
w, gap = 16.4, 4.5
for i, (txt, sub) in enumerate(steps):
    x = i * (w + gap) + 0.5
    ax.add_patch(FancyBboxPatch((x, 5), w, 14, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc='#eef3f8', ec='#3b5b7a', lw=1))
    ax.text(x + w / 2, 12, txt, ha='center', va='center', fontsize=6.8, linespacing=1.15)
    if sub: ax.text(x + w / 2, 2.3, sub, ha='center', va='center', fontsize=6.3, color='#555555', style='italic')
    if i < len(steps) - 1:
        ax.annotate('', xy=(x + w + gap - 0.4, 12), xytext=(x + w + 0.4, 12),
                    arrowprops=dict(arrowstyle='->', color='#3b5b7a', lw=1))
fig.savefig(dest / 'pilot_pipeline.pdf', bbox_inches='tight'); fig.savefig(dest / 'pilot_pipeline.png', dpi=300, bbox_inches='tight')
