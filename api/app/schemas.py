from pydantic import BaseModel, Field
from typing import Optional


class PredictionInput(BaseModel):
    mean_radius: float = Field(..., gt=0, description="Raio médio do tumor (mm)", example=14.5)
    mean_texture: float = Field(..., gt=0, description="Textura média", example=19.3)
    mean_perimeter: float = Field(..., gt=0, description="Perímetro médio (mm)", example=92.0)
    mean_area: float = Field(..., gt=0, description="Área média (mm²)", example=654.0)
    mean_smoothness: float = Field(..., gt=0, description="Suavidade média", example=0.096)
    mean_compactness: float = Field(..., gt=0, description="Compacidade média", example=0.107)
    mean_concavity: float = Field(..., gt=0, description="Concavidade média", example=0.091)
    mean_concave_points: float = Field(..., gt=0, description="Pontos côncavos médios", example=0.048)
    mean_symmetry: float = Field(..., gt=0, description="Simetria média", example=0.181)
    mean_fractal_dimension: float = Field(..., gt=0, description="Dimensão fractal média", example=0.063)
    radius_error: float = Field(..., gt=0, description="Erro do raio", example=0.432)
    texture_error: float = Field(..., gt=0, description="Erro de textura", example=1.05)
    perimeter_error: float = Field(..., gt=0, description="Erro do perímetro", example=2.97)
    area_error: float = Field(..., gt=0, description="Erro da área", example=28.6)
    smoothness_error: float = Field(..., gt=0, description="Erro de suavidade", example=0.006)
    compactness_error: float = Field(..., gt=0, description="Erro de compacidade", example=0.016)
    concavity_error: float = Field(..., gt=0, description="Erro de concavidade", example=0.021)
    concave_points_error: float = Field(..., gt=0, description="Erro de pontos côncavos", example=0.009)
    symmetry_error: float = Field(..., gt=0, description="Erro de simetria", example=0.019)
    fractal_dimension_error: float = Field(..., gt=0, description="Erro de dimensão fractal", example=0.003)
    worst_radius: float = Field(..., gt=0, description="Pior raio", example=16.6)
    worst_texture: float = Field(..., gt=0, description="Pior textura", example=25.5)
    worst_perimeter: float = Field(..., gt=0, description="Pior perímetro (mm)", example=107.3)
    worst_area: float = Field(..., gt=0, description="Pior área (mm²)", example=880.6)
    worst_smoothness: float = Field(..., gt=0, description="Pior suavidade", example=0.132)
    worst_compactness: float = Field(..., gt=0, description="Pior compacidade", example=0.255)
    worst_concavity: float = Field(..., gt=0, description="Pior concavidade", example=0.277)
    worst_concave_points: float = Field(..., gt=0, description="Piores pontos côncavos", example=0.115)
    worst_symmetry: float = Field(..., gt=0, description="Pior simetria", example=0.289)
    worst_fractal_dimension: float = Field(..., gt=0, description="Pior dimensão fractal", example=0.083)

    model_config = {
        "json_schema_extra": {
            "example": {
                "mean_radius": 14.5, "mean_texture": 19.3, "mean_perimeter": 92.0,
                "mean_area": 654.0, "mean_smoothness": 0.096, "mean_compactness": 0.107,
                "mean_concavity": 0.091, "mean_concave_points": 0.048,
                "mean_symmetry": 0.181, "mean_fractal_dimension": 0.063,
                "radius_error": 0.432, "texture_error": 1.05, "perimeter_error": 2.97,
                "area_error": 28.6, "smoothness_error": 0.006, "compactness_error": 0.016,
                "concavity_error": 0.021, "concave_points_error": 0.009,
                "symmetry_error": 0.019, "fractal_dimension_error": 0.003,
                "worst_radius": 16.6, "worst_texture": 25.5, "worst_perimeter": 107.3,
                "worst_area": 880.6, "worst_smoothness": 0.132, "worst_compactness": 0.255,
                "worst_concavity": 0.277, "worst_concave_points": 0.115,
                "worst_symmetry": 0.289, "worst_fractal_dimension": 0.083
            }
        }
    }


class PredictionOutput(BaseModel):
    prediction: int = Field(..., description="Classe predita: 0 = Maligno, 1 = Benigno")
    label: str = Field(..., description="Rótulo textual da predição")
    probability_malignant: float = Field(..., description="Probabilidade de ser maligno (0–1)")
    probability_benign: float = Field(..., description="Probabilidade de ser benigno (0–1)")
    confidence: str = Field(..., description="Nível de confiança: Alta, Média ou Baixa")


class ModelInfo(BaseModel):
    model_type: str
    feature_count: int
    classes: list[str]
    metrics: dict
    status: str
