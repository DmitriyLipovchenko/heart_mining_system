from pathlib import Path
import numpy as np
import tensorflow as tf


def build_image_cnn(input_shape: tuple[int, int, int] = (64, 64, 3), num_classes: int = 2) -> tf.keras.Model:
    if num_classes <= 2:
        loss_fn = "binary_crossentropy"
        out_units = 1
        out_act = "sigmoid"
    else:
        loss_fn = "sparse_categorical_crossentropy"
        out_units = num_classes
        out_act = "softmax"

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(out_units, activation=out_act),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model


def build_text_cnn(
    vocab_size: int = 2000,
    max_len: int = 32,
    embedding_dim: int = 32,
    num_classes: int = 2,
) -> tf.keras.Model:
    if num_classes <= 2:
        loss_fn = "binary_crossentropy"
        out_units = 1
        out_act = "sigmoid"
    else:
        loss_fn = "sparse_categorical_crossentropy"
        out_units = num_classes
        out_act = "softmax"

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(max_len,)),
        tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim),
        tf.keras.layers.Conv1D(filters=32, kernel_size=3, activation="relu"),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dense(24, activation="relu"),
        tf.keras.layers.Dense(out_units, activation=out_act),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model


def generate_synthetic_signal_images(
    num_samples: int = 240,
    img_size: int = 64,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    X = np.zeros((num_samples, img_size, img_size, 3), dtype=np.float32)
    y = np.zeros((num_samples,), dtype=np.int32)
    t = np.linspace(0, 4 * np.pi, img_size, dtype=np.float32)

    for i in range(num_samples):
        label = i % 2
        y[i] = label
        base = rng.normal(0.1, 0.05, size=(img_size, img_size)).astype(np.float32)

        if label == 0:
            wave = 0.5 + 0.35 * np.sin(t + rng.uniform(0, np.pi))
        else:
            wave = 0.5 + 0.4 * np.sin(3.2 * t + rng.uniform(0, np.pi)) + 0.15 * np.cos(7.0 * t)

        row_idx = np.clip((wave * (img_size - 1)).astype(int), 0, img_size - 1)
        for col in range(img_size):
            r0 = max(0, row_idx[col] - 1)
            r1 = min(img_size, row_idx[col] + 2)
            base[r0:r1, col] = 0.95 if label == 1 else 0.75

        X[i, :, :, 0] = np.clip(base + (0.15 if label == 1 else 0.0), 0.0, 1.0)
        X[i, :, :, 1] = np.clip(base + (0.15 if label == 0 else 0.0), 0.0, 1.0)
        X[i, :, :, 2] = np.clip(1.0 - base * 0.4, 0.0, 1.0)

    return X, y, ["Нормальний ритм (0)", "Підвищене навантаження (1)"]


def load_images_from_folder(folder_path: str | Path, img_size: int = 64, max_per_class: int = 400):
    root = Path(folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Папку зображень не знайдено: {root}")

    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if len(class_dirs) < 2:
        raise ValueError("Для класифікації зображень оберіть папку з щонайменше двома підпапками класів.")

    images: list[np.ndarray] = []
    labels: list[int] = []
    class_names = [d.name for d in class_dirs]

    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    for idx, cdir in enumerate(class_dirs):
        files = [f for f in sorted(cdir.iterdir()) if f.is_file() and f.suffix.lower() in exts][:max_per_class]
        for fpath in files:
            try:
                img = tf.keras.utils.load_img(fpath, target_size=(img_size, img_size), color_mode="rgb")
                arr = tf.keras.utils.img_to_array(img) / 255.0
                images.append(arr.astype(np.float32))
                labels.append(idx)
            except Exception:
                continue

    if len(images) < 10:
        raise ValueError("Знайдено замало валідних зображень у підпапках класів.")

    return np.stack(images, axis=0), np.array(labels, dtype=np.int32), class_names



def get_clinical_demo_texts() -> tuple[list[str], np.ndarray]:
    high_risk_texts = [
        "Високий артеріальний тиск 165 на 100 та біль у грудях при підйомі сходами",
        "Задишка при мінімальному фізичному навантаженні і прискорене серцебиття",
        "Сильний головний біль, запаморочення, тиск 170, підвищений холестерин",
        "Тиснучий біль за грудиною, слабкість і підвищений тиск протягом тижня",
        "Стрибки тиску до 160, тахікардія, дискомфорт у ділянці серця",
        "Підвищений тиск, втома, набряки ніг та задишка у вечірній час",
    ]
    normal_texts = [
        "Стабільний тиск 118 на 76, самопочуття добре, регулярна фізична активність",
        "Скарг немає, пульс у нормі, холестерин у межах референсу",
        "Нормальний артеріальний тиск, гарний сон, помірні тренування без дискомфорту",
        "Плановий огляд, тиск 120 на 80, скарг з боку серця немає",
        "Гарне самопочуття, активний спосіб життя, тиск в нормі",
        "Без скарг, нормальні показники тиску та пульсу після прогулянки",
    ]

    texts: list[str] = []
    labels: list[int] = []
    for _ in range(25):
        for txt in high_risk_texts:
            texts.append(txt)
            labels.append(1)
        for txt in normal_texts:
            texts.append(txt)
            labels.append(0)

    return texts, np.array(labels, dtype=np.int32)