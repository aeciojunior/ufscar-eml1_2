import pickle
import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL_PATH = Path("/app/models/model.pkl")

_artifact: dict | None = None

FEATURE_MAP = {
    "mean_radius": "mean radius",
    "mean_texture": "mean texture",
    "mean_perimeter": "mean perimeter",
    "mean_area": "mean area",
    "mean_smoothness": "mean smoothness",
    "mean_compactness": "mean compactness",
    "mean_concavity": "mean concavity",
    "mean_concave_points": "mean concave points",
    "mean_symmetry": "mean symmetry",
    "mean_fractal_dimension": "mean fractal dimension",
    "radius_error": "radius error",
    "texture_error": "texture error",
    "perimeter_error": "perimeter error",
    "area_error": "area error",
    "smoothness_error": "smoothness error",
    "compactness_error": "compactness error",
    "concavity_error": "concavity error",
    "concave_points_error": "concave points error",
    "symmetry_error": "symmetry error",
    "fractal_dimension_error": "fractal dimension error",
    "worst_radius": "worst radius",
    "worst_texture": "worst texture",
    "worst_perimeter": "worst perimeter",
    "worst_area": "worst area",
    "worst_smoothness": "worst smoothness",
    "worst_compactness": "worst compactness",
    "worst_concavity": "worst concavity",
    "worst_concave_points": "worst concave points",
    "worst_symmetry": "worst symmetry",
    "worst_fractal_dimension": "worst fractal dimension",
}


def load_model() -> None:
    global _artifact
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo do modelo não encontrado: {MODEL_PATH}. "
            "Execute o notebook para gerar o arquivo models/model.pkl."
        )
    with open(MODEL_PATH, "rb") as f:
        _artifact = pickle.load(f)
    logger.info("Modelo carregado: %s", MODEL_PATH)


def get_artifact() -> dict:
    if _artifact is None:
        raise RuntimeError("Modelo não foi carregado. Verifique os logs de inicialização.")
    return _artifact


def input_to_array(data: dict) -> np.ndarray:
    artifact = get_artifact()
    feature_names = artifact["feature_names"]
    values = [data[k] for k in FEATURE_MAP if FEATURE_MAP[k] in feature_names]
    return np.array(values).reshape(1, -1)


def predict(data: dict) -> dict:
    artifact = get_artifact()
    pipeline = artifact["pipeline"]
    X = input_to_array(data)

    pred = int(pipeline.predict(X)[0])
    proba = pipeline.predict_proba(X)[0]

    prob_malignant = float(proba[0])
    prob_benign = float(proba[1])
    max_prob = max(prob_malignant, prob_benign)

    if max_prob >= 0.85:
        confidence = "Alta"
    elif max_prob >= 0.65:
        confidence = "Média"
    else:
        confidence = "Baixa"

    return {
        "prediction": pred,
        "label": artifact["target_names"][pred],
        "probability_malignant": prob_malignant,
        "probability_benign": prob_benign,
        "confidence": confidence,
    }
