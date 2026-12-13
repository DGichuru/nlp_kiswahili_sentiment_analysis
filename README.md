# Kiswahili Sentiment Analysis for Social Media Monitoring

Fine-tuning **AfroXLMR-base** on the **AfriSenti** Swahili dataset to classify short texts as `negative`, `neutral` or `positive`, with a pipeline for testing on Kenyan Kiswahili/Sheng text.

> MIT 8331 Natural Language Processing, Mini Project 2026 · Strathmore University
> Group members: *[add names and registration numbers]*

**Quick links**

| | |
| --- | --- |
| Fine-tuned model | <https://huggingface.co/Dgichuru/afroxlmr-base-swahili-sentiment> *(set the repo to **Public** in its Hugging Face settings so others can load it)* |
| Code and notebook | this repository |
| Demo | `python app/app.py` (see Section 6) |

---

## 1. Project overview

| Item | Detail |
| --- | --- |
| Problem | Three-class sentiment classification of Kiswahili social-media text |
| Language | Kiswahili (`swa`), plus Kenyan Kiswahili/English/Sheng code-switched text |
| Primary data | AfriSenti Swahili (SemEval-2023 Task 12), CC BY 4.0 |
| Supplementary data | Group-collected Kenyan/Sheng set, and the RideKE test set (optional) |
| Base model | [`Davlan/afro-xlmr-base`](https://huggingface.co/Davlan/afro-xlmr-base) |
| Baseline | TF-IDF + logistic regression |
| Optional comparisons | `xlm-roberta-base`, AfroLM (switch `RUN_COMPARISON = True` in the notebook) |
| Metrics | Accuracy, weighted F1, macro F1, per-class report, confusion matrix |
| Demo | Gradio app (`app/app.py`) |

The concept paper and slides are in the project submission. This repository holds everything needed to reproduce the results.

## 2. Results

All numbers are on the AfriSenti Swahili **test set (748 tweets)**, from a single run with seed 42 on a Kaggle Tesla T4. They are also written to `results/metrics_all_models.json`.

| Model | Accuracy | Weighted F1 | Macro F1 |
| --- | --- | --- | --- |
| TF-IDF + logistic regression | **0.579** | **0.574** | 0.484 |
| **AfroXLMR-base (fine-tuned)** | 0.544 | 0.551 | **0.530** |

**Per class (precision / recall / F1)**

| Class | TF-IDF + LogReg | AfroXLMR-base |
| --- | --- | --- |
| negative (80 tweets) | 0.361 / 0.275 / 0.312 | 0.417 / **0.625** / **0.500** |
| neutral (444 tweets) | 0.665 / 0.691 / 0.678 | 0.699 / 0.498 / 0.582 |
| positive (224 tweets) | 0.462 / 0.464 / 0.463 | 0.436 / 0.607 / 0.507 |

**Reading the results.** The fine-tuned model has the best macro F1 and finds far more negative and positive tweets (negative recall 0.28 → 0.63). It is weaker than the baseline on accuracy and weighted F1, because the class-weighted loss and macro-F1 model selection move predictions away from the dominant neutral class (neutral recall 0.69 → 0.50). It does **not** beat the baseline on every metric.

**Example predictions** (from the notebook demo cell):

| Text | Prediction |
| --- | --- |
| Huduma ya Safaricom leo ni mbovu sana, nimechoka kusubiri. | negative (0.94) |
| Asante sana kwa msaada wenu, mmefanya kazi nzuri! | positive (0.90) |
| Mkutano utafanyika kesho saa nne asubuhi. | neutral (0.66) |
| Hii app ni poa sana bro, imenisaidia kweli. | positive (0.86) |

**Not yet reported**
- `xlm-roberta-base` and AfroLM were not run (`RUN_COMPARISON = False`).
- Kenyan/Sheng transfer (Runs B and C): the pipeline has been tested end to end, but only on 90 **synthetic** seed rows (marked `synthetic_seed`), so no scores are reported. The notebook saves those test outputs with the suffix `_synthetic_test`. Replace the file with the group's real, annotated texts and re-run Section 5 of the notebook.

## 3. Repository structure

```
mini_project/
├── README.md
├── requirements.txt
├── .gitignore                  # keeps models/, checkpoints/ and *.zip out of Git
├── notebooks/
│   └── kiswahili_sentiment_finetuning.ipynb   # full pipeline: data → baseline → fine-tuning → evaluation → demo
├── data/
│   ├── raw/                    # AfriSenti Swahili as downloaded: swa_train_raw.csv, swa_dev_raw.csv, swa_test_raw.csv
│   ├── processed/              # cleaned files: swa_*_clean.csv, kenyan_sheng_clean.csv, kenyan_sheng_train70.csv, kenyan_sheng_test30.csv
│   └── kenyan/                 # group-collected, anonymised, labelled set: kenyan_sheng_labeled.csv
├── models/                     # NOT in Git: fine-tuned model lives on Hugging Face (Section 7)
├── results/
│   ├── metrics_all_models.json
│   ├── model_comparison.csv
│   ├── eda_label_and_length.png
│   ├── training_curves.png
│   ├── confusion_matrix_test.png
│   ├── misclassified_test.csv
│   └── run_B_vs_C*.csv          # Kenyan/Sheng runs (suffix _synthetic_test for the seed data)
├── scripts/
│   └── download_kaggle_output.py   # fetch data/, models/ and results/ from a saved Kaggle notebook version
└── app/
    └── app.py                  # Gradio demo
```

## 4. Requirements

- Python 3.10 or newer
- A GPU is strongly recommended for fine-tuning (Kaggle T4 works). Inference, the baseline and the demo run on CPU.
- Python packages are listed in `requirements.txt`: `transformers`, `datasets`, `accelerate`, `torch`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `gradio`, `huggingface_hub`.

## 5. Installation

```bash
git clone https://github.com/DGichuru/mini_project.git
cd mini_project

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 6. How to run

### Option A: Kaggle (recommended)

1. Create a new Kaggle notebook and upload `notebooks/kiswahili_sentiment_finetuning.ipynb` (File > Import Notebook).
2. In *Session options* set **Accelerator = GPU (T4)** and **Internet = On**.
3. **Run the first cell (`pip install`) once, before any other cell.** If you later see a `pyarrow ... binary incompatibility` error, restart the session and run again from the second cell (do not re-run the pip cell).
4. Run all remaining cells from top to bottom. The notebook will:
   1. download the AfriSenti Swahili files from the official GitHub repository,
   2. clean and save raw and processed CSVs,
   3. train and score the TF-IDF baseline,
   4. fine-tune `Davlan/afro-xlmr-base` and evaluate it on the test set,
   5. write metrics, plots and misclassified examples to `results/`,
   6. save the model to `models/afroxlmr_base_swa_sentiment/`,
   7. run the Kenyan/Sheng evaluation if the file is attached (see below),
   8. run a demo on four example sentences,
   9. zip `results/` (`project_outputs.zip`) and the model (`model_afroxlmr_base.zip`).
5. To get files out of Kaggle: click **Save Version (Save & Run All)**, then either download from the version's Output tab, or on your computer run `python scripts/download_kaggle_output.py <owner>/<notebook-slug> --dest .` (needs `pip install -U kaggle` and a Kaggle API token). Large files (the model) are better pushed to Hugging Face (Section 7).

### Option B: local machine or Colab

```bash
jupyter notebook notebooks/kiswahili_sentiment_finetuning.ipynb
```

The notebook writes to `./work/` when `/kaggle/working` is absent. Fine-tuning on CPU is possible but slow.

### Optional: model comparison

In the notebook, set `RUN_COMPARISON = True` to also fine-tune `xlm-roberta-base` and AfroLM under identical settings. Results are added to `results/model_comparison.csv`.

### Optional: Kenyan/Sheng evaluation (Runs B and C)

1. Upload your labelled file to Kaggle as a **Dataset** named `kenyan-sheng-sentiment` and attach it with *Add Input*. The notebook finds `kenyan_sheng_labeled.csv` automatically under `/kaggle/input`. Locally, put it at `data/kenyan/kenyan_sheng_labeled.csv` and set `KENYAN_CSV` in the notebook.
2. Required columns:

   | Column | Values |
   | --- | --- |
   | `text` | anonymised text (no handles, names, phone numbers or links) |
   | `label` | `negative`, `neutral` or `positive` |
   | `lang_tag` | `kiswahili`, `sheng` or `mix` |

3. Run the section "Kenyan / Sheng evaluation".
   - **Run B** scores the AfriSenti-trained model on the Kenyan/Sheng set (fixed 70/30 split, `random_state=42`).
   - **Run C** adds the 70% split to the training data, fine-tunes a new model, and scores it on the same held-out 30%, plus on the AfriSenti test set.
4. If the file has a `source` column containing `synthetic`, the notebook prints a warning and saves outputs with the suffix `_synthetic_test`. Use only real, annotated data for reported results.

### Run the demo

```bash
python app/app.py
```

Then open the local URL printed in the terminal. The first run downloads the model (about 1 GB) from Hugging Face. If the model repo is **private**, log in first:

```bash
pip install -U huggingface_hub
hf auth login        # paste a token with Read access
```

To host the demo, create a Hugging Face Space (Gradio) and upload `app/app.py` and `requirements.txt`.

## 7. Trained model

The fine-tuned weights are about 1 GB, which is over GitHub's 100 MB file limit, so they are hosted on the Hugging Face Hub and `models/` is in `.gitignore`:

**Model:** <https://huggingface.co/Dgichuru/afroxlmr-base-swahili-sentiment>

Load it by name (it downloads once, then runs from the cache):

```python
from transformers import pipeline

clf = pipeline("text-classification", model="Dgichuru/afroxlmr-base-swahili-sentiment", top_k=None)
print(clf("Huduma ya Safaricom leo ni mbovu sana"))
```

To keep a local copy in the `models/` folder:

```python
from huggingface_hub import snapshot_download
snapshot_download("Dgichuru/afroxlmr-base-swahili-sentiment", local_dir="models/afroxlmr_base_swa_sentiment")
```

**Uploading from Kaggle:** add a Kaggle secret named `HF_TOKENS` (Add-ons > Secrets) holding a Hugging Face token with **Write** access, then run the last cell of the notebook. If you see `403 ... don't have the rights to create a model`, the token is read-only or the repo name does not start with your exact Hugging Face username.

## 8. Data

- **AfriSenti Swahili:** Muhammad et al. (2023). Source: <https://github.com/afrisenti-semeval/afrisent-semeval-2023> (folder `data/swa`). Licence: CC BY 4.0. Splits: 1,810 train, 453 dev, 748 test.
- **Class balance:** about 59% neutral, 30% positive, 11% negative, which is why training uses class weights (negative 3.14, neutral 0.56, positive 1.11) and model selection uses macro F1.
- **Cleaning:** URLs → `http`, mentions → `@user`, whitespace collapsed, empty and duplicate training rows removed, and training texts that also appear in dev or test removed. This leaves **1,798** training tweets (12 removed).
- **Kenyan/Sheng set:** to be collected by the group from public posts and reviews, anonymised, and labelled independently by two annotators with disagreements resolved together; agreement reported as Cohen's kappa in the paper. Only public content is used. The file currently in `data/kenyan/` is a **synthetic seed** for pipeline testing, not real data.
- **RideKE (optional external test):** Etori and Gini (2024); check its licence and download terms before use.

## 9. Method summary

| Setting | Value |
| --- | --- |
| Model | AfroXLMR-base + linear classification head (3 classes) |
| Max length | 128 tokens |
| Optimiser | AdamW, lr 2e-5, weight decay 0.01, 10% warm-up, linear decay |
| Epochs / batch | 5 / 16 |
| Loss | Class-weighted cross-entropy |
| Model selection | Best dev macro F1 |
| Seed | 42 |
| Hardware | Kaggle Tesla T4 |

## 10. Reproducibility notes

- All runs set `SEED = 42`. GPU kernels are not fully deterministic, so expect small score differences between runs.
- Test sets are used once for final reporting. Hyperparameter choices are made on the dev set only.
- Library versions affect results and sometimes argument names. The notebook adapts to different `transformers` versions (for example `eval_strategy` and `warmup_steps`). Record yours with `pip freeze > requirements-frozen.txt` after a successful run.

## 11. Limitations

- The Swahili subset is small (about 3,000 tweets) and the test set has only 80 negative tweets, so scores are noisy. Run-to-run differences of a few points are normal: a second fine-tuning run with 63 extra synthetic rows scored 0.591 accuracy against 0.544 for the first, which says more about variance than about the extra data.
- The data reflects specific periods and topics on Twitter.
- The Kenyan/Sheng set is not yet collected, so transfer to Sheng and code-switched text is untested on real data.
- Sentiment labels for sarcasm and mixed-language text are subjective.
- Use predictions to support human review, not replace it.

## 12. Troubleshooting

| Problem | Fix |
| --- | --- |
| `pyarrow ... binary incompatibility` when importing `datasets` | Restart the Kaggle session (or run `import os; os._exit(0)`), then continue from the second cell. Run the pip cell only once, first. |
| `TrainingArguments ... unexpected keyword argument` | Use the notebook as provided; it adapts to the installed `transformers` version. |
| GitHub rejects the push: file larger than 100 MB | Keep `models/`, `checkpoints/` and `*.zip` out of Git (`.gitignore`) and use Hugging Face for the model. If a large file is already committed, remove it from the commit history before pushing. |
| `401` or "repository not found" loading the model | The Hugging Face repo is private or missing: make it public, or run `hf auth login`. |
| `403` creating the model repo from Kaggle | The token needs **Write** access, and the repo namespace must be your Hugging Face username. |
| Kenyan/Sheng cell says the file was not found | Attach the `kenyan-sheng-sentiment` dataset with *Add Input* and re-run the cell. |

## 13. References

- Muhammad et al. (2023). *AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages.* <https://arxiv.org/abs/2302.08956>
- Muhammad et al. (2023). *SemEval-2023 Task 12: Sentiment Analysis for African Languages.* <https://arxiv.org/abs/2304.06845>
- Alabi et al. (2022). *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning.* COLING 2022.
- Conneau et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale.* ACL 2020.
- Dossou et al. (2022). *AfroLM.* <https://huggingface.co/bonadossou/afrolm_active_learning>
- Etori and Gini (2024). *RideKE.* <https://arxiv.org/pdf/2502.06180>

## 14. Licence and acknowledgements

Code: MIT Licence (add a `LICENSE` file). Data: AfriSenti is CC BY 4.0, so please cite the authors above. Thanks to the Masakhane community and the AfriSenti authors.
