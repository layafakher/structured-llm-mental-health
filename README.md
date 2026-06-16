# Robust Mental Health Detection via Structured LLM Inference

Code for the ECML PKDD 2026 paper **"Robust Mental Health Detection via Structured LLM Inference: A Study of LangGraph and Chain-of-Verification"** by Laya Fakher and André Bauer (Illinois Institute of Technology).

The repository reproduces the paper's comparison between a **LangGraph**-based structured inference framework and **Chain-of-Verification (CoVe)** for binary mental health risk detection from longitudinal social media timelines, under a strict single-digit output constraint.

## Overview

Each user timeline is classified as risk (`1`) or no-risk (`0`). Rather than treating a single LLM call as the decision, both frameworks wrap the model in a controlled inference process:

- **LangGraph** — a stateful execution graph with deterministic control flow: `prompt → llm → parse → repair → abstain`. Outputs are validated by an external parser; invalid outputs trigger a stricter repair re-prompt with a bounded retry budget (`K = 2`); persistent failure terminates in explicit abstention (`⊥`).
- **CoVe** — the model generates a prediction, self-verifies its consistency, and revises once if it flags a disagreement. Control is model-internal, with no external validity check or abstention.

Beyond accuracy, precision, recall, and F1, the evaluation reports **coverage** (fraction of users with a valid final prediction), **repair/revision incidence**, and **true attempt-level recovery** (attempt-0 invalid → final valid).

## Tasks and data

| Task | Dataset | Users |
|------|---------|-------|
| Anorexia risk detection | CLEF eRisk 2024 Task 2 | 184 (92/92, balanced) |
| Depression detection | CLEF eRisk 2017 | 166 (balanced) |

**The datasets are not included in this repository.** Both are distributed by the CLEF eRisk organizers under data-use agreements and cannot be redistributed. Request access from the eRisk shared task and place the data locally as described below.

The code expects a user-level table with three columns:

- `ID` — user identifier
- `TEXT` — the user's posts concatenated in chronological order
- `LABEL` — binary user-level label (`0` / `1`)

The anorexia subset is built by undersampling the majority class to balance the classes (`random_state=42`), sampled once and frozen for all experiments.

## Models

All calls use deterministic decoding (`temperature=0.0`, `max_tokens=5`). GPT-4o is called through the OpenAI API; all other models are called through OpenRouter.

| Paper name | API | Model identifier |
|------------|-----|------------------|
| GPT-4o | OpenAI | `gpt-4o` |
| LLaMA-4 | OpenRouter | `meta-llama/llama-4-maverick` |
| Claude 3.5 Sonnet | OpenRouter | `anthropic/claude-3.5-sonnet` |
| Mistral-Nemo | OpenRouter | `mistralai/mistral-nemo` |
| DeepSeek v3.2 | OpenRouter | `deepseek/deepseek-v3.2` |
| Qwen | OpenRouter | `qwen/qwen3-vl-235b-a22b-instruct` |

Because these are hosted, closed-weight endpoints, results may drift if providers update the underlying models. The identifiers above are the exact strings used for the reported runs.

## Setup

Python 3.10+ is recommended. The notebook was developed and run in Google Colab.

```bash
pip install langgraph langchain-core openai requests pandas numpy scikit-learn tqdm openpyxl
```

Set both API keys as environment variables (the notebook also prompts for them interactively if unset):

```bash
export OPENAI_API_KEY="..."
export OPENROUTER_API_KEY="..."
```

If running in Colab, the first cells mount Google Drive and read the dataset from a folder you configure via `SST_HOME`. To run locally, replace the Drive mount and `SST_HOME` with a local path to your data.

## Running

The notebook is organized top to bottom:

1. **Data preparation** — load the eRisk table, balance the classes, and write `balanced_erisk2024_184users.csv`.
2. **LangGraph runs** — one section per model (GPT, LLaMA, Claude, Mistral, DeepSeek, Qwen). Each runs the full controller over every user and writes a predictions CSV and an attempts log.
3. **CoVe runs** — one section per model, mirroring the LangGraph sections.
4. **Evaluation** — coverage, classification metrics on valid predictions, invalid-output breakdown, repair/revision incidence, and true recovery.

Key settings (shared across all runs): `MAX_RETRIES = 2`, timeline truncation to the first `2000` characters, single-digit output contract, and a strict parser with a failure taxonomy (`empty_output`, `hedged_response`, `verbose_or_multiline`, `contains_digit_but_not_clean`, `no_valid_digit`). A lenient digit extractor is used **only** for diagnostic analysis and never affects validity decisions.

## Outputs

Each run produces two files per model:

- **`predictions_*.csv`** — one row per user: `ID`, `True_Label`, `Predicted_Label`, `Valid`, `Error_Type`, `Attempts_Used`, `Latency_ms_sum`, plus an attempt-0 snapshot for recovery analysis.
- **`attempts_*.jsonl`** — one record per attempt, including the raw model output, parse validity, and attempt index.

These map to the paper as follows: the predictions files yield **Table 1** (LangGraph) and **Table 2** (CoVe). The **Table 3** K-ablation (coverage at `K=0,1,2`) is reconstructed offline from the attempt-level records in the `attempts_*.jsonl` logs and requires no additional inference.

## Reproducibility notes

Deterministic decoding, a fixed sampling seed, a frozen balanced subset, and identical validation/retry rules across all models and both frameworks are intended to make runs comparable. Exact metric values may still vary slightly due to provider-side model updates and non-determinism in hosted inference.

## Ethical use

This code is for research only. The models are **not** intended for clinical diagnosis, real-time screening, or decisions about individuals, and predictions are not medical assessments. The eRisk data is used under the organizers' data-use agreements; no attempt was made to re-identify users. Report results only in aggregate. Any real-world use of LLMs for mental health analysis requires human oversight, explicit uncertainty signaling, and appropriate safeguards.

## Citation

```bibtex
@inproceedings{fakher2026robust,
  title     = {Robust Mental Health Detection via Structured LLM Inference:
               A Study of LangGraph and Chain-of-Verification},
  author    = {Fakher, Laya and Bauer, Andr\'e},
  booktitle = {Machine Learning and Knowledge Discovery in Databases (ECML PKDD 2026)},
  year      = {2026},
  publisher = {Springer},
  note      = {To appear}
}
```

## License

<!-- Add a license (e.g., MIT) and replace this line. -->
