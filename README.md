# AI Health Assistant

A multimodal prototype that helps patients understand chest X-ray results. It
analyzes an uploaded chest X-ray with a convolutional neural network, extracts
the written findings from the accompanying radiology report, compares the two,
and explains them in plain language.

It is an educational project. It does not provide medical diagnoses.

## What it does

1. You upload a chest X-ray (PNG or JPG) and its radiology report (PDF).
2. A DenseNet121 model scores the image for five thoracic conditions:
   atelectasis, cardiomegaly, pleural effusion, pneumonia, and pneumothorax.
3. The report text is extracted and scanned for mentions of those same
   conditions, handling negation ("no pneumonia") and uncertainty
   ("possible effusion").
4. Image scores and report findings are compared.
5. A language model turns the combination into patient-friendly text, with a
   local fallback if it is unavailable.

## Quick start

```bash
git clone https://github.com/ZoeStarace/ai-health-assistant.git
cd ai-health-assistant

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install -r requirements.txt

streamlit run app.py
```

The app opens at http://localhost:8501.

Sample files for testing are in `data/`.

### Optional: patient-friendly explanations

The explanation step uses Amazon Bedrock. Without credentials the app still
runs and shows a simpler locally generated explanation instead. To enable
Bedrock, create a `.env` file:

```
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_REGION=us-east-1
```

## The trained model

`models/densenet121_best.pt` (28 MB) ships with this repository, so the app
works immediately after cloning. No download step is needed.

See `models/README.md` for its architecture and test-set performance.

## Reproducing the image model

Training is in `notebooks/train_image_model.ipynb`. It is written to run on
Kaggle, where the dataset is hosted, so no 45 GB download is required.

1. Create a Kaggle account and verify your phone number (needed for free GPU).
2. Open the [NIH Chest X-rays dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data).
3. Choose "New notebook" from the dataset's menu. The data attaches automatically.
4. Upload `notebooks/train_image_model.ipynb`.
5. Under Session options, set Accelerator to **GPU T4 x2**.
6. Run all cells. Training takes about 3 hours.

Outputs land in `/kaggle/working/`: `densenet121_best.pt`, `history.json`,
`test_results.csv`.

### Method summary

- **Data:** NIH ChestX-ray14, 112,120 images from 30,805 patients.
- **Split:** 70/15/15 **by patient ID**, so no patient appears in more than
  one split. Verified by assertion in the notebook. A random split by image
  would leak, since patients average 3.6 images each and one has 184.
- **Preprocessing:** resize to 224x224, convert to 3 channels, normalize with
  ImageNet statistics.
- **Augmentation:** rotation up to 10 degrees plus small shifts and scaling,
  on the training split only. No horizontal flips, because a mirrored chest
  places the heart on the wrong side and would corrupt the cardiomegaly signal.
- **Model:** DenseNet121 pretrained on ImageNet, classifier replaced with a
  5-output layer. The same architecture CheXNet used on this dataset.
- **Loss:** binary cross-entropy with per-condition positive weights, capped
  at 10, so rare conditions are not ignored. Pneumonia is only 1.3% of the
  data.
- **Training:** AdamW, learning rate 1e-4, 5 epochs, mixed precision, batch
  size 64. The epoch with the best validation macro AUROC is kept.

### Results

Macro AUROC **0.843** on the held-out test set. Per-condition numbers are in
`models/README.md`.

## Project structure

```
├── app.py                  Streamlit interface
├── data_contract.md        Agreed format between the image and report components
├── requirements.txt
├── data/                   Sample report files for testing
├── models/
│   └── densenet121_best.pt Trained image model
├── notebooks/
│   └── train_image_model.ipynb
└── src/
    ├── image_model.py      Loads the CNN, scores an X-ray
    ├── pdf_extractor.py    Pulls findings and impression text out of a PDF
    ├── condition_detector.py  Finds conditions in report text, with negation
    ├── llm_comparator.py   Compares image scores against report findings
    ├── run_pipeline.py     Ties the report side together
    └── explanation.py
```

## Limitations

- Labels in ChestX-ray14 were text-mined from radiology reports rather than
  verified image by image, so they contain noise. Measured accuracy is capped
  by that.
- Pneumonia performs worst (AUROC 0.739). It is the rarest condition in the
  dataset.
- The report component has only been tested on synthetic reports, since the
  public dataset does not distribute real report text.
- Roughly 40% of the dataset is AP view, typically taken on sicker patients.
  View position therefore correlates with disease and is a confounder.

## Team

Zoe Starace, Shane Hourani, Shreya Bharath
CS 450, Fall 2026
