from pathlib import Path
import json

import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

# Google Colab paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Training configuration
IMAGE_SIZE = 180
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42

CLASS_NAMES = ["fresh", "rotten"]

tf.keras.utils.set_random_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("Dataset location:", DATA_DIR)


# Collect image paths
def collect_images():
    paths = []
    labels = []

    for label, class_name in enumerate(CLASS_NAMES):

        folder = DATA_DIR / class_name

        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

        image_files = sorted(
            p for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        )

        print(f"{class_name}: {len(image_files)} images")

        if len(image_files) < 10:
            raise ValueError(
                f"Add at least 10 images to {folder}"
            )

        paths.extend(str(p) for p in image_files)
        labels.extend([label] * len(image_files))

    return paths, labels


# Image preprocessing
def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMAGE_SIZE, IMAGE_SIZE]
    )

    return image, label


# Create TensorFlow datasets
def make_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            len(paths),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    return dataset.prefetch(tf.data.AUTOTUNE)


# Build CNN model
def build_model():

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
        ),

        tf.keras.layers.Rescaling(1.0 / 255),

        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),

        tf.keras.layers.Conv2D(
            32, 3, activation="relu"
        ),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(
            64, 3, activation="relu"
        ),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(
            128, 3, activation="relu"
        ),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.GlobalAveragePooling2D(),

        tf.keras.layers.Dense(
            128, activation="relu"
        ),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            2, activation="softmax"
        )
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# Train and evaluate model
def main():

    paths, labels = collect_images()

    # Split into training and remaining data
    (
        train_paths,
        remaining_paths,
        train_labels,
        remaining_labels
    ) = train_test_split(
        paths,
        labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    # Split validation and testing data
    (
        val_paths,
        test_paths,
        val_labels,
        test_labels
    ) = train_test_split(
        remaining_paths,
        remaining_labels,
        test_size=0.50,
        random_state=SEED,
        stratify=remaining_labels
    )

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))
    print("Testing images:", len(test_paths))

    train_data = make_dataset(
        train_paths,
        train_labels,
        training=True
    )

    val_data = make_dataset(
        val_paths,
        val_labels
    )

    test_data = make_dataset(
        test_paths,
        test_labels
    )

    model = build_model()

    model.summary()

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    # Start CNN training
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[early_stopping]
    )

    # Save trained model
    model.save(MODEL_DIR / "food_model.keras")

    # Evaluate on test images
    predictions = model.predict(test_data, verbose=1)

    predicted_labels = np.argmax(
        predictions,
        axis=1
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            test_labels,
            predicted_labels,
            labels=[0, 1],
            average="macro",
            zero_division=0
        )
    )

    metrics = {
        "accuracy": float(
            accuracy_score(test_labels, predicted_labels)
        ),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": confusion_matrix(
            test_labels,
            predicted_labels,
            labels=[0, 1]
        ).tolist(),
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "train_count": len(train_paths),
        "validation_count": len(val_paths),
        "test_count": len(test_paths)
    }

    # Save performance metrics
    with open(
        MODEL_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    # Save training history
    training_history = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    with open(
        MODEL_DIR / "training_history.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(training_history, file, indent=4)

    print("\nTraining completed successfully.")
    print(f"Test accuracy: {metrics['accuracy']:.2%}")
    print(f"Model saved in: {MODEL_DIR}")


# Run training
main()