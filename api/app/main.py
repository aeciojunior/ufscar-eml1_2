from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.model import load_model, predict, get_artifact
from app.schemas import PredictionInput, PredictionOutput, ModelInfo

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Carregando modelo...")
    load_model()
    logger.info("API pronta.")
    yield
    logger.info("Encerrando API.")


app = FastAPI(
    title="Cancer Detection API",
    description=(
        "API para predição de tumores de mama como **malignos** ou **benignos** "
        "com base em características extraídas de imagens de biópsia (FNA).\n\n"
        "**Dataset:** Wisconsin Breast Cancer Dataset  \n"
        "**Modelo:** Random Forest com StandardScaler  \n"
        "**Fonte:** Scikit-learn built-in datasets"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["Status"])
def root():
    return {"status": "online", "service": "Cancer Detection API", "version": "1.0.0"}


@app.get("/health", tags=["Status"])
def health():
    try:
        get_artifact()
        return {"status": "healthy", "model_loaded": True}
    except RuntimeError:
        return JSONResponse(status_code=503, content={"status": "unhealthy", "model_loaded": False})


@app.get("/model/info", response_model=ModelInfo, tags=["Modelo"])
def model_info():
    """Retorna metadados do modelo carregado em produção."""
    artifact = get_artifact()
    return {
        "model_type": type(artifact["pipeline"].named_steps["clf"]).__name__,
        "feature_count": len(artifact["feature_names"]),
        "classes": list(artifact["target_names"]),
        "metrics": artifact["metrics"],
        "status": "loaded",
    }


@app.post("/predict", response_model=PredictionOutput, tags=["Predição"])
def make_prediction(body: PredictionInput):
    """
    Realiza a predição para um tumor com base nas 30 características clínicas fornecidas.

    - **prediction**: 0 = Maligno, 1 = Benigno
    - **probability_malignant**: probabilidade do tumor ser maligno (0–1)
    - **confidence**: Alta (≥85%), Média (≥65%), Baixa (<65%)
    """
    try:
        result = predict(body.model_dump())
        return result
    except Exception as exc:
        logger.exception("Erro ao realizar predição")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/batch", tags=["Predição"])
def batch_prediction(bodies: list[PredictionInput]):
    """
    Realiza predições para múltiplos tumores em uma única requisição.
    Aceita uma lista de objetos com as mesmas características do endpoint `/predict`.
    """
    if len(bodies) > 100:
        raise HTTPException(status_code=400, detail="Máximo de 100 amostras por requisição.")
    try:
        results = [predict(b.model_dump()) for b in bodies]
        return {"count": len(results), "predictions": results}
    except Exception as exc:
        logger.exception("Erro no batch")
        raise HTTPException(status_code=500, detail=str(exc))
