import streamlit as st
import torch
import json
from torchvision import models, transforms
from PIL import Image, ImageOps
import numpy as np
import cv2

# ----------------------------
# PAGE TITLE
# ----------------------------
st.set_page_config(page_title="Plant Disease Detector", layout="centered")
st.title("🌿 Plant Disease Detector")
st.write("Upload a clear photo of a plant leaf and click **Scan Leaf**")

# ----------------------------
# LOAD CLASS NAMES
# ----------------------------
with open("class_names.json", "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

# ----------------------------
# LOAD DISEASE NOTES
# ----------------------------
with open("disease_notes.json", "r", encoding="utf-8") as f:
    DISEASE_NOTES = json.load(f)

# ----------------------------
# LOAD PLANT DISEASE MODEL
# ----------------------------
@st.cache_resource
def load_plant_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = torch.nn.Sequential(
        torch.nn.Dropout(0.2),
        torch.nn.Linear(model.classifier[1].in_features, 38)
    )
    state_dict = torch.load("mobilenetv2_plant.pth", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model

plant_model = load_plant_model()

# ----------------------------
# IMAGE TRANSFORMS
# ----------------------------
plant_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

# ----------------------------
# BASIC LEAF CROP
# ----------------------------
def leaf_crop(pil_img):
    img = np.array(pil_img)
    if img.shape[2] == 4:  # remove alpha
        img = img[:, :, :3]

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    # Green, yellow, brown ranges
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    lower_yellow = np.array([15, 40, 40])
    upper_yellow = np.array([35, 255, 255])
    lower_brown = np.array([10, 40, 20])
    upper_brown = np.array([20, 255, 150])

    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)

    combined_mask = cv2.bitwise_or(mask_green, mask_yellow)
    combined_mask = cv2.bitwise_or(combined_mask, mask_brown)

    # Find contours
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pil_img  # fallback: use original image

    # Pick largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    cropped = img[y:y+h, x:x+w]
    cropped_pil = Image.fromarray(cropped)
    return cropped_pil

# ----------------------------
# IMAGE UPLOAD
# ----------------------------
uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Scan Leaf"):
        with st.spinner("Analyzing leaf..."):

            # --------- CROP ----------
            leaf_img = leaf_crop(image)

            # Auto-rotate
            leaf_img = ImageOps.exif_transpose(leaf_img)

            # Resize for model
            img_tensor = plant_transform(leaf_img).unsqueeze(0)

            # --------- RUN MODEL ----------
            with torch.no_grad():
                outputs = plant_model(img_tensor)
                probs = torch.softmax(outputs, dim=1)[0]

            confidence, index = torch.max(probs, 0)
            confidence = confidence.item() * 100
            predicted_class = CLASS_NAMES[str(index.item())]

            # --------- DISPLAY ----------
            st.subheader("🧪 Result")
            st.write(f"**Prediction:** {predicted_class}")
            st.write(f"**Confidence:** {confidence:.2f}%")

            note = DISEASE_NOTES.get(predicted_class, "")
            if "healthy" in predicted_class.lower():
                st.success("✅ Leaf looks healthy")
                if note:
                    st.success(f"💡 Note: {note}")
            else:
                if confidence > 85:
                    st.error(f"⚠️ Disease detected! 💡 Note: {note}")
                elif confidence > 65:
                    st.warning(f"⚠️ Disease suspected. 💡 Note: {note}")
                else:
                    st.info(f"⚠️ Possible disease. 💡 Note: {note}")
