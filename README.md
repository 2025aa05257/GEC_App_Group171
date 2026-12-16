# GrammarLens – Grammar Error Detection & Correction (Group 171)

NLP Applications (AIMLCZG519) assignment. A Flask + HTML/CSS/JS web application that detects,
classifies and corrects grammatical errors with a **hybrid** engine: a pretrained T5 model,
spaCy dependency rules and an over-correction guard.

| Member | BITS ID |
|---|---|
| KADARMOHIDEEN N | 2025aa05257 |
| SANKARAGOMATHY E | 2025aa05177 |
| PRAKARTI PANAGARIA | 2025aa05584 |
| RISHITOSH GOUR | 2025aa05968 |

## 1. Requirements
* Python 3.10 – 3.13 (64-bit)
* Java 17+ (only for the LanguageTool baseline engine)
* ~3 GB free disk (models are downloaded on first run: T5-base ≈ 900 MB, GPT-2 ≈ 550 MB, LanguageTool ≈ 260 MB)
* Internet on the first run (Hugging Face, LanguageTool download)

## 2. Install
```bash
cd GEC_App_Group171
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/macOS: source venv/bin/activate)
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU-only PyTorch (smaller)
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
On Windows you can instead double-click **`run_windows.bat`**. It does all of the above and starts the app.

## 3. Run the web application
```bash
python app.py
```
Open **http://127.0.0.1:5000**. The first start takes 1–3 minutes while the models download and load.
* Type or paste text, then click **Check Grammar** (or press Ctrl+Enter). **Clear** resets the page.
* The *Engine* selector switches between Hybrid (default), T5 only, Hybrid without guard, Rules only and LanguageTool.

### REST API
```bash
curl -X POST http://127.0.0.1:5000/correct -H "Content-Type: application/json" \
     -d "{\"text\": \"She go to college every day. They was playing cricket.\"}"
```
Optional field `"engine"`: `hybrid | t5 | hybrid_noguard | rules | languagetool`. Other endpoints: `GET /health`, `GET /engines`.

## 4. Reproduce the dataset preparation and evaluation
```bash
python data/prepare_dataset.py                 # Task 1: cleans the Kaggle/JFLEG data, builds samples
python evaluation/evaluate.py                  # 55-sentence test set (illustrative + unseen + controls)
python evaluation/evaluate.py --data evaluation/kaggle_test_sample.csv --tag kaggle_test
python evaluation/evaluate.py --data evaluation/kaggle_dev_sample.csv  --tag kaggle_dev
python evaluation/overcorrection_analysis.py   # clean-text over-correction test + guard margin sweep
```
Results are written to `evaluation/results/` (metrics_*.csv, predictions_*.csv).

## 5. GPU / Prayogshala deployment
The models run on CUDA automatically when a GPU is available (`GEC_DEVICE=cpu|cuda` overrides this).
To deploy in the BITS Prayogshala GPU lab (JupyterLab), follow **`deploy/PRAYOGSHALA_GUIDE.md`** and run **`deploy/Prayogshala_Deploy.ipynb`**.
The frontend uses relative URLs, so it also works behind the JupyterLab proxy at `…/proxy/5000/`.

## 6. Project structure
```
app.py                     Flask backend (Layer 2): /correct, /health, /engines
gec/pipeline.py            NLP engine orchestration, preprocessing, guard, JSON output
gec/rules.py               spaCy rule-based detector for 7 error categories
gec/classify.py            ERRANT edit type -> error category + explanations
gec/models.py              T5 corrector, GPT-2 scorer, LanguageTool wrapper (inference only)
static/                    Frontend (Layer 1): index.html, style.css, app.js (fetch API)
data/raw/                  Kaggle dataset (train_updated.csv, eval_updated.csv)
data/prepare_dataset.py    Task 1 preprocessing
data/processed/            cleaned data, category statistics, dev/test samples
evaluation/                test sets, evaluate.py, overcorrection_analysis.py, results/
screenshots/               application screenshots (prayogshala/ for the GPU-lab deployment)
deploy/                    Prayogshala deployment notebook and guide
report/                    technical report (.docx)
```

## 7. Notes
* **Pretrained models are used for inference only. Nothing is trained or fine-tuned in this project.**
  The models are `vennify/t5-base-grammar-correction` (GEC) and `gpt2` (fluency scoring for the guard).
* You can swap in another model with environment variables, e.g. `GEC_MODEL=prithivida/grammar_error_correcter_v1 GEC_PREFIX="gec: "`.
* The guard margins can be tuned via `GUARD_MARGIN`, `GUARD_MARGIN_DELETE`, `GUARD_MARGIN_RISKY` and `GUARD_RULE_MARGIN`.
