# embeddings/clip_embeddings.py
# MUST be first
import warnings
warnings.filterwarnings("ignore", message="Using a slow image processor*")

from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import os


# Load model once (simple style)
model_name = "openai/clip-vit-base-patch32"
clip_model = CLIPModel.from_pretrained(model_name)
clip_processor = CLIPProcessor.from_pretrained(model_name)
device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model.to(device)
clip_model.eval()

def embed_text_clip(text: str):
    """Return a 512-dim CLIP embedding for text."""
    inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        features = clip_model.get_text_features(**inputs)
    features = torch.nn.functional.normalize(features, p=2, dim=-1)
    return features.cpu().numpy()[0].tolist()

def embed_image_clip(image_path: str):
    """Return a 512-dim CLIP embedding for an image file."""
    image = Image.open(image_path).convert("RGB")
    inputs = clip_processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
    features = torch.nn.functional.normalize(features, p=2, dim=-1)
    return features.cpu().numpy()[0].tolist()
