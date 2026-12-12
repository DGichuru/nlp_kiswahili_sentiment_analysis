# Kiswahili Sentiment Analysis for Social Media Monitoring

Fine-tuning **AfroXLMR-base** on the **AfriSenti** Swahili dataset to classify short texts as `negative`, `neutral` or `positive`, with an extra test on Kenyan Kiswahili/Sheng text.

> MIT 8331 Natural Language Processing, Mini Project 2026 · Strathmore University
> Group members: *[add names and registration numbers]*

---

## 1. Project overview

| Item | Detail |
| --- | --- |
| Problem | Three-class sentiment classification of Kiswahili social-media text |
| Language | Kiswahili (`swa`), plus Kenyan Kiswahili/English/Sheng code-switched text |
| Primary data | AfriSenti Swahili (SemEval-2023 Task 12), CC BY 4.0 |
| Supplementary data | Group-collected Kenyan/Sheng set, and RideKE test set (optional) |
| Base model | [`Davlan/afro-xlmr-base`](https://huggingface.co/Davlan/afro-xlmr-base) |
| Comparison | TF-IDF + logistic regression, `xlm-roberta-base`, AfroLM |
| Metrics | Accuracy, weighted F1, macro F1, per-class report, confusion matrix |
| Demo | Gradio app (`app/app.py`) |

The concept paper and slides are in the project submission. This repository holds everything needed to reproduce the results.

## 2. Results

Test-set results on AfriSenti Swahili (748 tweets). Fill in after running the notebook; the numbers are also written to `results/metrics_all_models.json`.

| Model | Accuracy | Weighted F1 | Macro F1 |
| --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.579 | 0.574 | 0.484 |
| xlm-roberta-base | *fill* | *fill* | *fill* |
| AfroLM | *fill* | *fill* | *fill* |
| **AfroXLMR-base (selected)** | *fill* | *fill* | *fill* |

Transfer to Kenyan/Sheng text (Run B) and with local data added (Run C): *add table from `results/`*.

## 3. Repository structure

```
kiswahili-sentiment/
├── README.md
├── requirements.txt
├── notebooks/
│   └── kiswahili_sentiment_finetuning.ipynb   # full pipeline: data → baseline → fine-tuning → evaluation → demo
├── data/
│   ├── raw/                  # AfriSenti Swahili as downloaded: swa_train_raw.csv, swa_dev_raw.csv, swa_test_raw.csv
│   ├── processed/            # cleaned files: swa_*_clean.csv, kenyan_sheng_clean.csv
│   └── kenyan/               # group-collected, anonymised, labelled set: kenyan_sheng_labeled.csv
├── models/
│   └── afroxlmr_base_swa_sentiment/   # saved fine-tuned model + tokenizer (or a link, see Section 7)
├── results/
│   ├── metrics_all_models.json
│   ├── model_comparison.csv
│   ├── eda_label_and_length.png
│   ├── training_curves.png
│   ├── confusion_matrix_test.png
│   └── misclassified_test.csv
├── scripts/
│   └── download_kaggle_output.py   # fetch data/ and models/ from a Kaggle notebook output
└── app/
    └── app.py                # Gradio demo
```

## 4. Requirements

- Python 3.10 or newer
- A GPU is strongly recommended for fine-tuning (Kaggle T4/P100 works). Inference and the baseline run on CPU.
- Python packages are listed in `requirements.txt`: `transformers`, `datasets`, `accelerate`, `torch`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `gradio`.

## 5. Installation

```bash
git clone <your-repo-url>
cd kiswahili-sentiment

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 6. How to run

### Option A: Kaggle (recommended)

1. Create a new Kaggle notebook and upload `notebooks/kiswahili_sentiment_finetuning.ipynb` (File > Import Notebook).
2. In *Session options* set **Accelerator = GPU (T4 x2 or P100)** and **Internet = On**.
3. Run all cells from top to bottom. The notebook will:
   1. download the AfriSenti Swahili files from the official GitHub repository,
   2. clean and save raw and processed CSVs,
   3. train and score the TF-IDF baseline,
   4. fine-tune `Davlan/afro-xlmr-base` and evaluate it on the test set,
   5. write metrics, plots and misclassified examples to `results/`,
   6. save the model to `models/afroxlmr_base_swa_sentiment/`.
4. The last cell deletes the large `checkpoints/` folder and creates `data_and_models.zip`. Download it from the Output tab, or run `python scripts/download_kaggle_output.py <owner>/<notebook-slug>` on your computer (needs `pip install kaggle` and a Kaggle API token).

### Option B: local machine or Colab

```bash
jupyter notebook notebooks/kiswahili_sentiment_finetuning.ipynb
```

The notebook writes to `./work/` when `/kaggle/working` is absent. Fine-tuning on CPU is possible but slow.

### Optional: model comparison

In the notebook, set `RUN_COMPARISON = True` to also fine-tune `xlm-roberta-base` and AfroLM under identical settings.

### Optional: Kenyan/Sheng evaluation (Runs B and C)

1. Place your labelled file at `data/kenyan/kenyan_sheng_labeled.csv` (or upload it to Kaggle and change `KENYAN_CSV` in the notebook).
2. Required columns:

   | Column | Values |
   | --- | --- |
   | `text` | anonymised text (no handles, names, phone numbers or links) |
   | `label` | `negative`, `neutral` or `positive` |
   | `lang_tag` | `kiswahili`, `sheng` or `mix` |

3. Run the section "Kenyan / Sheng evaluation". Run C instructions are in the markdown cell below it.

### Run the demo

```bash
python app/app.py
```

Then open the local URL printed in the terminal. To host it, create a Hugging Face Space (Gradio) and upload `app/app.py` and `requirements.txt`; set `MODEL_PATH` to your model's Hub id.

## 7. Trained model

The fine-tuned model weights are about 1 GB, which is over GitHub's 100 MB file limit, so they are hosted on the Hugging Face Hub instead of in this repository (`models/` is in `.gitignore`):

**Model on Hugging Face:** *[add link, e.g. https://huggingface.co/YOUR_HF_USERNAME/afroxlmr-base-swahili-sentiment]*

Load it directly by name (it downloads once, then runs offline from the cache):

```python
from transformers import pipeline
clf = pipeline("text-classification", model="YOUR_HF_USERNAME/afroxlmr-base-swahili-sentiment", top_k=None)
clf("Huduma ya Safaricom leo ni mbovu sana")
```

To get a local copy in the `models/` folder:

```python
from huggingface_hub import snapshot_download
snapshot_download("YOUR_HF_USERNAME/afroxlmr-base-swahili-sentiment", local_dir="models/afroxlmr_base_swa_sentiment")
```

## 8. Data

- **AfriSenti Swahili:** Muhammad et al. (2023). Source: <https://github.com/afrisenti-semeval/afrisent-semeval-2023> (folder `data/swa`). Licence: CC BY 4.0. Splits: 1,810 train, 453 dev, 748 test.
- **Class balance:** about 59% neutral, 30% positive, 11% negative, which is why training uses class weights and model selection uses macro F1.
- **Cleaning:** URLs → `http`, mentions → `@user`, whitespace collapsed, empty and duplicate training rows removed, and training texts that also appear in dev or test removed (12 rows).
- **Kenyan/Sheng set:** collected by the group from public posts and reviews, anonymised, labelled independently by two annotators with disagreements resolved together; agreement reported as Cohen's kappa in the paper. Only public content is used.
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

## 10. Reproducibility notes

- All runs set `SEED = 42`. GPU kernels are not fully deterministic, so expect small score differences between runs.
- Test sets are used once for final reporting. Hyperparameter choices are made on the dev set only.
- Library versions affect results slightly. Record yours with `pip freeze > requirements-frozen.txt` after a successful run.

## 11. Limitations

The Swahili subset is small (about 3,000 tweets), so scores are noisy. The data reflects specific periods and topics on Twitter. The Kenyan/Sheng set is small and may not represent all users. Sentiment labels for sarcasm and mixed-language text are subjective. Use predictions to support human review, not replace it.

## 12. References

- Muhammad et al. (2023). *AfriSenti: A Twitter Sentiment Analysis Benchmark for African Languages.* <https://arxiv.org/abs/2302.08956>
- Muhammad et al. (2023). *SemEval-2023 Task 12: Sentiment Analysis for African Languages.* <https://arxiv.org/abs/2304.06845>
- Alabi et al. (2022). *Adapting Pre-trained Language Models to African Languages via Multilingual Adaptive Fine-Tuning.* COLING 2022.
- Conneau et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale.* ACL 2020.
- Dossou et al. (2022). *AfroLM.* <https://huggingface.co/bonadossou/afrolm_active_learning>
- Etori and Gini (2024). *RideKE.* <https://arxiv.org/pdf/2502.06180>

## 13. Licence and acknowledgements

Code: MIT Licence (add a `LICENSE` file). Data: AfriSenti is CC BY 4.0, so please cite the authors above. Thanks to the Masakhane community and the AfriSenti authors.
