# When Should Vision Models Ask for Help? A DART-inspired tool-budget pilot

Group: Eric Jones, Aiden Lauser, Kira Simms. Course final report on **DART: Leveraging Multi-Agent Disagreement for Tool Recruitment in Multimodal Reasoning** (Sivakumaran et al., EACL 2026; [paper](https://aclanthology.org/2026.eacl-long.253/), [authors' code](https://github.com/nsivaku/dart)).

## What this repository is (and is not)

The completed experiment is a **20-question A-OKVQA validation pilot**: one Qwen2.5-VL-3B model prompted three ways, Tesseract OCR, YOLO11n object detection, a global RGB summary, a simple text-only tool recruiter, and a Qwen judge, compared under five tool budgets (No Tools, Full, Top-2, Top-1, Random-1).

It is **not** a run of the authors' `nsivaku/dart` code and not a faithful reproduction of DART. The authors' default config places three 7-8B agents and a planner on four separate GPUs (and needs FlashAttention and a CUDA `llama-cpp-python`), which we could not provide on one Colab T4. The report states this explicitly. Published DART numbers in the report (A-OKVQA 68.9%, MMMU 65.5%) are quoted from the paper and are not our measurements. Scores here are an *approximate VQA-style agreement score*, not official benchmark accuracy.

## Headline results (n = 20, audited)

| Condition | Score | Mean tool calls |
|---|---|---|
| No Tools | 48.33% | 0.00 |
| Full | 53.33% | 1.00 |
| Top-2 | 48.33% | 0.70 |
| Top-1 | 48.33% | 0.35 |
| Random-1 | 48.33% | 0.35 |

Tools were recruited on 7/20 questions. Full beat No Tools on one item and tied on 19. The paired bootstrap 95% interval for the +5.0 pp difference is [0, 15] pp, so it is not conclusive. Two answer-parsing errors in the original judge output were corrected after inspection (see `results/audit_corrections.json` and the report appendix); the pre-audit export is kept in `results/all_predictions.csv`.

## Layout

- `code/DART_Colab_48h_Pilot.ipynb` - executed Colab notebook (inference + audit cells, outputs included)
- `code/analyze_pilot.py` - GPU-free verification, bootstrap and Figure 2 generation
- `code/make_pipeline_figure.py` - Figure 1
- `results/` - raw and audited CSVs, `audit_corrections.json`, `verified_statistics.json`, figures. `reconstructed_audited_predictions.csv` is an analysis reconstruction, **not** the original Colab `audited_predictions.csv` export.
- `paper/` - LaTeX source (`main.tex`, `references.bib`, figures) plus the official ACL `acl.sty` / `acl_natbib.bst`

## Reproduce the numbers (no GPU, about a minute)

```bash
python -m pip install pandas numpy matplotlib
python code/analyze_pilot.py \
  --raw results/all_predictions.csv \
  --corrections results/audit_corrections.json \
  --audit-summary results/audited_summary.csv \
  --outdir results
python code/make_pipeline_figure.py results
```

The script fails loudly if the corrected means or tool counts stop matching `results/audited_summary.csv`.

## Re-run the model experiment (Google Colab, T4 GPU)

1. Upload `code/DART_Colab_48h_Pilot.ipynb` to [Colab](https://colab.research.google.com/) and select **Runtime > Change runtime type > T4 GPU**.
2. Run cells top to bottom (installs `transformers>=4.52,<5`, `accelerate`, `datasets`, Ultralytics, pytesseract and the `tesseract-ocr` binary). Mount Google Drive when asked; outputs go to `MyDrive/DART_Colab_Pilot/`.
3. Keep `SEED=2026` and `N_QUESTIONS=20` to reproduce the SHA-256 ordered sample from `HuggingFaceM4/A-OKVQA` (validation).
4. The pipeline makes three initial Qwen calls, a recruiter call on disagreement, and one judge call per distinct evidence set. YOLO11n runs on CPU.
5. Cache behaviour: existing `questions/<qid>.json` files are skipped. Use a new output directory for a fresh run.
6. After the run, execute the results cell and then the **audit** cell. The first results table uses the pre-audit parser; the audited table is the reported one.

Known limitation for any rerun: the judge can emit an agent label ("Agent 1: icing") instead of an answer; a structured output should be used. Timing columns include recruiter time in the No-Tools control and are not valid end-to-end latencies, so tool-call counts are the cost proxy.

## Build the report PDF

`paper/` is a complete Overleaf project: upload it as a zip (or open the official [ACL template](https://www.overleaf.com/latex/templates/association-for-computational-linguistics-acl-conference/jvxskxpnznfj) and copy `main.tex`, `references.bib` and `figures/` into it). Set `\repourl` near the top of `main.tex` to this repository's URL, then compile with pdfLaTeX + BibTeX. Locally: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## Sources

[A-OKVQA](https://huggingface.co/datasets/HuggingFaceM4/A-OKVQA), [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), [Ultralytics YOLO](https://docs.ultralytics.com/).
