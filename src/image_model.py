"""Chest X-ray image model.

Loads a fine-tuned DenseNet121 and returns one probability per condition,
in the format fixed by data_contract.md:

    {"image_id": "...", "predictions": {"pneumonia": 0.78, ...}}

The probabilities are independent. This is multi-label classification, so
they are not expected to sum to 1.

Training code: notebooks/train_image_model.ipynb
Weights:       models/densenet121_best.pt
"""

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Order must match the order used during training.
TRAIN_LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]

# Training label -> the key name used everywhere else in this project.
CONTRACT_NAMES = {
    "Atelectasis": "atelectasis",
    "Cardiomegaly": "cardiomegaly",
    "Effusion": "pleural_effusion",
    "Pneumonia": "pneumonia",
    "Pneumothorax": "pneumothorax",
}

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "models" / "densenet121_best.pt"

IMG_SIZE = 224

# Must match the evaluation transform used in training: resize, then
# normalize with the ImageNet statistics the pretrained weights expect.
_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

_model = None
_device = None


def _build_model():
    """DenseNet121 with the classifier resized to our five conditions."""
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, len(TRAIN_LABELS))
    return model


def load_model(weights_path=None):
    """Load the trained model once and keep it in memory.

    Called automatically by predict(). Raises FileNotFoundError with a
    pointer to the README if the weights file is missing.
    """
    global _model, _device

    if _model is not None:
        return _model

    path = Path(weights_path) if weights_path else WEIGHTS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {path}. "
            "Download densenet121_best.pt and place it in models/. "
            "See the README section 'Getting the trained model'."
        )

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model()
    model.load_state_dict(torch.load(path, map_location=_device))
    model.to(_device)
    model.eval()

    _model = model
    return _model


def predict(image, image_id="UNKNOWN", weights_path=None):
    """Score one chest X-ray.

    image: a PIL.Image, or a path to an image file.
    Returns the dict described in data_contract.md.
    """
    model = load_model(weights_path)

    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB")

    tensor = _TRANSFORM(image).unsqueeze(0).to(_device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    predictions = {
        CONTRACT_NAMES[label]: round(float(probs[i]), 4)
        for i, label in enumerate(TRAIN_LABELS)
    }

    return {"image_id": image_id, "predictions": predictions}


def predict_probs(image, weights_path=None):
    """Just the predictions dict, for callers that don't need image_id."""
    return predict(image, weights_path=weights_path)["predictions"]
