from flask import Flask, request, jsonify
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn
import json

app = Flask(__name__)

# --------------------------
# Load the model properly
# --------------------------
model = models.mobilenet_v2(pretrained=False)

# Correct classifier structure to match pretrained weights
model.classifier[1] = nn.Sequential(
    nn.Dropout(0.2),
    nn.Linear(model.classifier[1].in_features, 38)
)

# Load the pretrained weights
state_dict = torch.load("mobilenetv2_plant.pth", map_location=torch.device('cpu'))
model.load_state_dict(state_dict)

# Set model to evaluation mode
model.eval()

# --------------------------
# Load class names
# --------------------------
with open("class_names.json") as f:
    classes = json.load(f)

# --------------------------
# Image preprocessing
# --------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --------------------------
# Flask route
# --------------------------
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']
    img = Image.open(file).convert("RGB")
    img_t = transform(img).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_t)
        _, predicted = outputs.max(1)

    disease_name = classes[str(predicted.item())]

    return jsonify({"prediction": disease_name})

# --------------------------
# Run the server
# --------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
