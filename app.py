import streamlit as st
import torch
import timm
import numpy as np
from PIL import Image
from pathlib import Path

# PAGE SETTINGS
st.set_page_config(
    page_title="AI-Based Anemia Screening",
    page_icon="🔬",
    layout="wide"
)

st.title("AI-Based Anemia Screening System")
st.write("MobileNetV4 Image Screening Application")

MODEL_PATH = Path(__file__).with_name(
    "anemia_mobilenetv4.pth"
)

# LOAD MODEL
@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "anemia_mobilenetv4.pth not found!"
        )

    model = timm.create_model(
        "mobilenetv4_conv_small",
        pretrained=False,
        num_classes=2
    )

    weights = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)
    model.eval()

    return model


# IMAGE PREPROCESSING
def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    arr = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    mean = np.array(
        [0.485, 0.456, 0.406],
        dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225],
        dtype=np.float32
    )

    arr = (arr - mean) / std
    arr = arr.transpose(2, 0, 1)

    tensor = torch.from_numpy(
        arr.astype(np.float32)
    ).unsqueeze(0)

    return tensor


# PREDICTION
def predict_image(image, model):

    input_tensor = preprocess_image(image)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(
            output, dim=1
        )[0].numpy()

    classes = ["Anemia", "Non-Anemia"]

    index = int(np.argmax(probabilities))

    return classes[index], probabilities


# IMAGE UPLOAD
st.header("Image Upload")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Conjunctiva Image")

    eye_image = st.file_uploader(
        "Upload Eye Image",
        type=["jpg", "jpeg", "png"],
        key="eye"
    )

with col2:
    st.subheader("2. Nailbed Image")

    nail_image = st.file_uploader(
        "Upload Nailbed Image",
        type=["jpg", "jpeg", "png"],
        key="nail"
    )


# IMAGE QUALITY AND PREVIEW
st.header("Image Quality Check")

if eye_image:
    eye = Image.open(eye_image).convert("RGB")
    st.image(eye, caption="Conjunctiva Image")
    st.write("Eye Image Size:", eye.size)

if nail_image:
    nail = Image.open(nail_image).convert("RGB")
    st.image(nail, caption="Nailbed Image")
    st.write("Nail Image Size:", nail.size)


# IMAGE PREPROCESSING DISPLAY
st.header("Image Preprocessing")

if eye_image:
    eye_resized = eye.resize((224, 224))
    st.image(
        eye_resized,
        caption="Resized Conjunctiva Image"
    )

if nail_image:
    nail_resized = nail.resize((224, 224))
    st.image(
        nail_resized,
        caption="Resized Nailbed Image"
    )


# COLOR ANALYSIS
st.header("Image Color Analysis")

if eye_image:
    eye_rgb = np.array(eye_resized)
    eye_color = eye_rgb.mean(axis=(0, 1))

    st.subheader("Conjunctiva RGB Values")
    st.write("Red:", round(float(eye_color[0]), 2))
    st.write("Green:", round(float(eye_color[1]), 2))
    st.write("Blue:", round(float(eye_color[2]), 2))

if nail_image:
    nail_rgb = np.array(nail_resized)
    nail_color = nail_rgb.mean(axis=(0, 1))

    st.subheader("Nailbed RGB Values")
    st.write("Red:", round(float(nail_color[0]), 2))
    st.write("Green:", round(float(nail_color[1]), 2))
    st.write("Blue:", round(float(nail_color[2]), 2))


# AI MODEL PREDICTION
st.header("AI Model Prediction")

if st.button("Run AI Prediction"):

    if not eye_image and not nail_image:
        st.warning("Please upload an image first.")

    else:
        try:
            model = load_model()

            if eye_image:
                st.subheader("Conjunctiva Image Result")

                predicted_class, probabilities = (
                    predict_image(eye, model)
                )

                st.success(
                    f"Predicted Class: {predicted_class}"
                )

                st.write(
                    f"Anemia Score: "
                    f"{probabilities[0] * 100:.2f}%"
                )

                st.write(
                    f"Non-Anemia Score: "
                    f"{probabilities[1] * 100:.2f}%"
                )

            if nail_image:
                st.subheader("Nailbed Image Result")

                predicted_class, probabilities = (
                    predict_image(nail, model)
                )

                st.success(
                    f"Predicted Class: {predicted_class}"
                )

                st.write(
                    f"Anemia Score: "
                    f"{probabilities[0] * 100:.2f}%"
                )

                st.write(
                    f"Non-Anemia Score: "
                    f"{probabilities[1] * 100:.2f}%"
                )

            st.success("Image Testing Completed!")

        except Exception as error:
            st.error(f"Model Error: {error}")


st.divider()

st.info(
    "MobileNetV4 | PyTorch | Image Processing | "
    "AI Model Prediction"
)

st.caption("B.Tech AI & DS Mini Project")