from pathlib import Path
import pickle
import zipfile
import tensorflow as tf


def save_keras_model(model: tf.keras.Model, target_path: str | Path) -> Path:
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() not in {".keras", ".h5"}:
        path = path.with_suffix(".keras")
    model.save(path)
    return path


def load_keras_model(model_path: str | Path) -> tf.keras.Model:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл моделі не знайдено: {path}")
    return tf.keras.models.load_model(path)


def save_artifact(obj, target_path: str | Path) -> Path:
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != ".pkl":
        path = path.with_suffix(".pkl")
    with path.open("wb") as f:
        pickle.dump(obj, f)
    return path


def load_artifact(artifact_path: str | Path):
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл артефакту не знайдено: {path}")
    with path.open("rb") as f:
        return pickle.load(f)


def archive_to_zip(source_path: str | Path, zip_path: str | Path) -> Path:
    src = Path(source_path)
    dst = Path(zip_path)
    if not src.exists():
        raise FileNotFoundError(f"Об'єкт для архівації не знайдено: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.suffix.lower() != ".zip":
        dst = dst.with_suffix(".zip")

    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if src.is_dir():
            for file_item in src.rglob("*"):
                if file_item.is_file():
                    zf.write(file_item, arcname=file_item.relative_to(src.parent))
        else:
            zf.write(src, arcname=src.name)

    return dst


def extract_zip_archive(zip_path: str | Path, extract_dir: str | Path) -> Path:
    src = Path(zip_path)
    dst = Path(extract_dir)
    if not src.exists():
        raise FileNotFoundError(f"Архів не знайдено: {src}")

    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src, "r") as zf:
        zf.extractall(dst)

    return dst