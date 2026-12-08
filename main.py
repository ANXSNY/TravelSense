from fastapi.responses import FileResponse
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from service.predict import load_models, predict_review
from fastapi.staticfiles import StaticFiles

# Load models once when the server starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.models = load_models()
    yield


app = FastAPI(
    title="Tourist Reviews ABSA API",
    description="Aspect-Based Sentiment Analysis of tourist reviews",
    version="1.0.0",
    lifespan=lifespan
)
app.mount("/static", StaticFiles(directory="static"), name="static")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# Request format
class ReviewRequest(BaseModel):
    text: str = Field(min_length=1)
    lang: str = Field(default="en")


# Response format
class AspectResult(BaseModel):
    aspect_category: str
    sentiment: str
    category_score: float


class ReviewResponse(BaseModel):
    overall: str
    aspects: list[AspectResult]


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/analyze", response_model=ReviewResponse)
def analyze_review(request: ReviewRequest):

    if request.lang not in ["ru", "en"]:
        raise HTTPException(
            status_code=400,
            detail="Language must be 'ru' or 'en'"
        )

    try:
        result = predict_review(
            request.text,
            app.state.models
        )
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
@app.get("/health")
def health_check():
    models_loaded = hasattr(app.state, "models") and app.state.models is not None
    return {
        "status": "ok" if models_loaded else "error",
        "models_loaded": models_loaded
    }
