# main.py

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import os
import torchvision.models as models # Added models import

# Define the ObjectDetector class (must be the same as during training)
from torch.nn import Dropout, Identity, Linear, Module, ReLU, Sequential, Sigmoid

class ObjectDetector(Module):
    def __init__(self, baseModel, numClasses):
        super(ObjectDetector, self).__init__()
        self.baseModel = baseModel
        self.numClasses = numClasses

        self.regressor = Sequential(
            Linear(baseModel.fc.in_features, 128),
            ReLU(),
            Linear(128, 64),
            ReLU(),
            Linear(64, 32),
            ReLU(),
            Linear(32, 4),
            Sigmoid()
        )
        self.classifier = Sequential(
            Linear(baseModel.fc.in_features, 512),
            ReLU(),
            Dropout(),
            Linear(512, 512),
            ReLU(),
            Dropout(),
            Linear(512, self.numClasses)
        )
        self.baseModel.fc = Identity()

    def forward(self, x):
        features = self.baseModel(x)
        bboxRegressor = self.regressor(features)
        classClassifier = self.classifier(features)
        return (bboxRegressor, classClassifier)

# Configuration and Model Loading
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "detector.pth" # Relative path for the Docker container
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224
CLASS_LABELS = ['non-vehicle', 'vehicle']

model = None # Initialize model to None

# Image preprocessing transformations
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

app = FastAPI()

@app.on_event("startup")
async def startup_event():
    """Load the model when the FastAPI application starts."""
    global model
    print(f"Loading model from {MODEL_PATH} to {DEVICE}...")
    try:
        # Ensure baseModel is correctly instantiated before passing to ObjectDetector
        baseModel = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        for param in baseModel.parameters():
            param.requires_grad = False
        model = ObjectDetector(baseModel, numClasses=2)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        model.to(DEVICE)
        print("Model loaded successfully!")
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {e}")

class PredictionResult(BaseModel):
    predicted_label: str
    confidence: float

@app.post("/predict", response_model=PredictionResult)
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet. Please wait.")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    processed_image = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred_bboxes, pred_labels = model(processed_image)
        probabilities = torch.nn.functional.softmax(pred_labels, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)

    predicted_label = CLASS_LABELS[predicted_idx.item()]
    confidence_score = confidence.item()

    return {"predicted_label": predicted_label, "confidence": confidence_score}

@app.get("/health")
async def health_check():
    if model is not None:
        return {"status": "ok", "message": "Model is loaded and ready."}
    else:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")