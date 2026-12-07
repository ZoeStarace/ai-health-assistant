# Models

## densenet121_best.pt

The trained image model. DenseNet121, pretrained on ImageNet and fine-tuned
on the NIH ChestX-ray14 dataset for multi-label classification of five
thoracic conditions.

- **Size:** 28 MB
- **Input:** a 224x224 RGB image, normalized with ImageNet statistics
- **Output:** 5 independent probabilities (atelectasis, cardiomegaly,
  pleural effusion, pneumonia, pneumothorax)
- **Loaded by:** `src/image_model.py`
- **Produced by:** `notebooks/train_image_model.ipynb`

### Test set performance

Evaluated on 16,312 images from 4,621 patients held out by patient ID.

| Condition | Positives | AUROC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Cardiomegaly | 434 | 0.918 | 0.246 | 0.643 | 0.356 |
| Effusion | 2,059 | 0.884 | 0.373 | 0.818 | 0.513 |
| Pneumothorax | 852 | 0.869 | 0.318 | 0.534 | 0.399 |
| Atelectasis | 1,615 | 0.805 | 0.235 | 0.717 | 0.354 |
| Pneumonia | 190 | 0.739 | 0.076 | 0.047 | 0.058 |
| **Macro average** | | **0.843** | | | |

Precision, recall and F1 are reported at a fixed 0.5 threshold, which is not
an optimal operating point for a model trained with class weighting. AUROC is
threshold-free and is the primary metric.
