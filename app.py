from pathlib import Path
from datetime import datetime
import json

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "food_model.keras"
METRICS_PATH = MODEL_DIR / "metrics.json"
HISTORY_PATH = MODEL_DIR / "training_history.json"

st.set_page_config(
    page_title="FoodGuard AI",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- PROFESSIONAL THEME ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f3f6f4;
    color: #18352b;
}

[data-testid="stSidebar"] {
    background-color: #e1ece6;
    border-right: 1px solid #c5d8cc;
}

[data-testid="stSidebar"] * {
    color: #18352b;
}

h1, h2, h3, h4, p, label {
    color: #18352b;
}

.hero {
    background: linear-gradient(120deg, #174d3b, #28765a);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 22px;
}

.hero h1 {
    color: #ffffff !important;
    margin: 0;
    font-size: 36px;
}

.hero p {
    color: #e4f3eb !important;
    margin-top: 10px;
    font-size: 17px;
}

.info-card {
    background: #ffffff;
    border: 1px solid #d4e2d9;
    border-radius: 15px;
    padding: 18px;
    margin-bottom: 14px;
    color: #18352b;
}

.result-card {
    background: #e1f2e7;
    border: 1px solid #8db99c;
    border-radius: 15px;
    padding: 20px;
    color: #173f2b;
}

div.stButton > button {
    background: #216348;
    color: white !important;
    border: 1px solid #216348;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #174d36;
    color: white !important;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #d4e2d9;
    border-radius: 14px;
    padding: 16px;
}

[data-testid="stFileUploader"] {
    background: #ffffff;
    border-radius: 12px;
    padding: 12px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HELPER FUNCTIONS ----------------

def hero(title, subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def get_images(class_name):
    folder = DATA_DIR / class_name

    if not folder.exists():
        return []

    return sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )


def read_json(path):
    if not path.exists():
        return {}

    with open(path, encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_model(model_path):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


def predict_image(image):
    model = load_model(str(MODEL_PATH))
    metadata = read_json(METRICS_PATH)

    size = metadata.get("image_size", 180)
    class_names = metadata.get(
        "class_names", ["fresh", "rotten"]
    )

    processed = image.convert("RGB").resize((size, size))

    # Normalization is included inside the trained model.
    image_array = np.asarray(
        processed, dtype=np.float32
    )

    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(
        image_array, verbose=0
    )[0]

    class_index = int(np.argmax(probabilities))

    return (
        class_names[class_index].title(),
        float(probabilities[class_index])
    )


if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

metrics = read_json(METRICS_PATH)
training_history = read_json(HISTORY_PATH)

fresh_images = get_images("fresh")
rotten_images = get_images("rotten")


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("🍎 FoodGuard AI")
    st.caption("Food Quality Classification")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "📂 Dataset Explorer",
            "📸 Image Detection",
            "📊 Model Performance",
            "📈 Training Results",
            "🕘 Prediction History",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    if MODEL_PATH.exists():
        st.success("Model file available")
    else:
        st.warning("Model training required")

    st.caption("FoodGuard AI | Deep Learning Project")


# ---------------- HOME PAGE ----------------

if page == "🏠 Home":

    hero(
        "🍎 FOODGUARD AI",
        "Smart Food Quality Classification Using Deep Learning"
    )

    st.subheader("Project Overview")

    st.write("""
    FoodGuard AI uses a Convolutional Neural Network
    to classify supported fruit and vegetable images
    as visually Fresh or Rotten.

    Upload an image, analyse it, and view the model's
    prediction and confidence score.
    """)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Dataset Images",
        len(fresh_images) + len(rotten_images)
    )

    col2.metric("Fresh Images", len(fresh_images))
    col3.metric("Rotten Images", len(rotten_images))

    accuracy = metrics.get("accuracy")

    col4.metric(
        "Test Accuracy",
        f"{accuracy:.2%}" if accuracy is not None else "N/A"
    )

    st.subheader("How It Works")

    st.markdown("""
    <div class="info-card">
        <b>Step 1 — Upload Image</b><br>
        Select a supported fruit or vegetable image.
    </div>
    <div class="info-card">
        <b>Step 2 — Image Processing</b><br>
        Prepare the image for the CNN model.
    </div>
    <div class="info-card">
        <b>Step 3 — AI Classification</b><br>
        Predict Fresh or Rotten based on visible patterns.
    </div>
    <div class="info-card">
        <b>Step 4 — View Result</b><br>
        Display the predicted class and confidence score.
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Select Image Detection from the sidebar to test an image."
    )

    st.warning(
        "Visual assessment only. This application cannot "
        "certify that food is safe to eat."
    )


# ---------------- DATASET EXPLORER ----------------

elif page == "📂 Dataset Explorer":

    hero(
        "📂 Dataset Explorer",
        "Explore labelled food images used for model development."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Fresh", len(fresh_images))
    col2.metric("Rotten", len(rotten_images))
    col3.metric(
        "Total",
        len(fresh_images) + len(rotten_images)
    )

    selected_class = st.selectbox(
        "Select image category",
        ["Fresh", "Rotten"]
    )

    images = (
        fresh_images
        if selected_class == "Fresh"
        else rotten_images
    )

    if not images:
        st.warning(
            "No images found. Add images to the dataset folder."
        )
    else:
        count = st.slider(
            "Number of sample images",
            min_value=1,
            max_value=min(12, len(images)),
            value=min(6, len(images))
        )

        columns = st.columns(3)

        for i, path in enumerate(images[:count]):
            try:
                with Image.open(path) as image:
                    columns[i % 3].image(
                        image.copy(),
                        caption=f"{selected_class} — {path.name}",
                        use_container_width=True
                    )
            except OSError:
                columns[i % 3].warning(
                    f"Unable to read {path.name}"
                )


# ---------------- IMAGE DETECTION ----------------

elif page == "📸 Image Detection":

    hero(
        "📸 Food Image Detection",
        "Upload a food image for visual quality classification."
    )

    uploaded_file = st.file_uploader(
        "Upload Fruit or Vegetable Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:
            image = ImageOps.exif_transpose(
                Image.open(uploaded_file)
            ).convert("RGB")
        except OSError:
            st.error("The uploaded file could not be read as an image.")
            st.stop()

        left, right = st.columns(2)

        with left:
            st.subheader("Image Preview")
            st.image(
                image,
                use_container_width=True
            )

        with right:
            st.subheader("Prediction Result")

            if not MODEL_PATH.exists():
                st.warning(
                    "Train the model first using train_model.py."
                )

            elif st.button(
                "🔍 Analyse Image",
                use_container_width=True
            ):
                try:
                    with st.spinner("Analysing image..."):
                        prediction, confidence = predict_image(image)

                    st.success(f"Predicted Class — {prediction}")

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2%}"
                    )

                    st.progress(confidence)

                    st.session_state.prediction_history.append({
                        "Date": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Image": uploaded_file.name,
                        "Prediction": prediction,
                        "Confidence": f"{confidence:.2%}"
                    })

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

    else:
        st.info(
            "Upload a JPG or PNG image to begin."
        )

    st.caption(
        "Visual assessment only. Confidence is a model score "
        "and does not measure food safety."
    )


# ---------------- MODEL PERFORMANCE ----------------

elif page == "📊 Model Performance":

    hero(
        "📊 Model Performance",
        "Review classification results on the held-out test dataset."
    )

    if not metrics:
        st.warning(
            "Performance metrics are available after model training."
        )

    else:
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}"
        )

        col2.metric(
            "Precision",
            f"{metrics['precision']:.2%}"
        )

        col3.metric(
            "Recall",
            f"{metrics['recall']:.2%}"
        )

        col4.metric(
            "F1 Score",
            f"{metrics['f1_score']:.2%}"
        )

        st.caption("Precision, recall and F1 use macro averaging.")

        st.subheader("Dataset Split")

        split_data = pd.DataFrame({
            "Dataset": ["Training", "Validation", "Testing"],
            "Images": [
                metrics["train_count"],
                metrics["validation_count"],
                metrics["test_count"]
            ]
        })

        st.bar_chart(
            split_data.set_index("Dataset")
        )

        st.subheader("Confusion Matrix")

        matrix = pd.DataFrame(
            metrics["confusion_matrix"],
            index=["Actual Fresh", "Actual Rotten"],
            columns=["Predicted Fresh", "Predicted Rotten"]
        )

        st.dataframe(
            matrix,
            use_container_width=True
        )

        st.caption(
            "Rows show actual labels. Columns show predicted labels."
        )


# ---------------- TRAINING RESULTS ----------------

elif page == "📈 Training Results":

    hero(
        "📈 Training Results",
        "Monitor model accuracy and loss across training epochs."
    )

    if not training_history:
        st.warning(
            "Training graphs will appear after model training."
        )

    else:
        epochs = range(
            1,
            len(training_history["accuracy"]) + 1
        )

        history_df = pd.DataFrame(
            training_history,
            index=epochs
        )

        history_df.index.name = "Epoch"

        st.subheader("Accuracy Graph")

        st.line_chart(
            history_df[["accuracy", "val_accuracy"]]
        )

        st.subheader("Loss Graph")

        st.line_chart(
            history_df[["loss", "val_loss"]]
        )

        st.subheader("Training Summary")

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv().encode("utf-8")

        st.download_button(
            "Download Training Results",
            data=csv,
            file_name="training_results.csv",
            mime="text/csv"
        )


# ---------------- PREDICTION HISTORY ----------------

elif page == "🕘 Prediction History":

    hero(
        "🕘 Prediction History",
        "Review predictions made during this session."
    )

    if not st.session_state.prediction_history:
        st.info(
            "No predictions yet. Analyse an image first."
        )

    else:
        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Prediction History",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):
            st.session_state.prediction_history = []
            st.rerun()

    st.caption(
        "History is stored in the current Streamlit session."
    )


# ---------------- ABOUT PROJECT ----------------

elif page == "ℹ️ About Project":

    hero(
        "ℹ️ About FoodGuard AI",
        "Project objectives, technologies and limitations."
    )

    st.subheader("Project Title")

    st.write(
        "FoodGuard AI: Food Quality Detection Using Deep Learning"
    )

    st.subheader("Problem Statement")

    st.write("""
    Manual visual inspection can be time-consuming
    and can vary between observers. This project
    explores image classification for identifying
    visible signs of food deterioration.
    """)

    st.subheader("Objectives")

    st.markdown("""
    - Collect and organise labelled food images.
    - Preprocess images for CNN training.
    - Train a deep learning classification model.
    - Predict visually Fresh or Rotten categories.
    - Evaluate performance on unseen test images.
    - Provide a user-friendly Streamlit interface.
    """)

    st.subheader("Technologies Used")

    st.table(pd.DataFrame({
        "Technology": [
            "Python",
            "TensorFlow",
            "Keras",
            "Streamlit",
            "Pillow",
            "NumPy",
            "Scikit-learn",
            "Pandas"
        ],
        "Purpose": [
            "Programming",
            "Deep learning",
            "CNN development",
            "Web interface",
            "Image processing",
            "Array processing",
            "Dataset splitting and evaluation",
            "Result tables"
        ]
    }))

    st.subheader("Limitations")

    st.markdown("""
    - Predictions depend on the training dataset.
    - Poor lighting may affect results.
    - Unsupported food types may produce unreliable predictions.
    - Model confidence may be poorly calibrated.
    - Invisible contamination cannot be detected from a photo.
    """)

    st.warning(
        "This project is for educational visual assessment. "
        "It cannot certify food safety."
    )

    st.subheader("Future Scope")

    st.markdown("""
    - Support additional food categories.
    - Add camera capture.
    - Improve performance using transfer learning.
    - Add multilingual support.
    - Store prediction history in a database.
    """)