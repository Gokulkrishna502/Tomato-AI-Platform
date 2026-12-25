from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Tomato AI Platform",
    description="Centralized AI gateway for model routing, resilience, and observability.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "Welcome to Tomato AI Platform", "status": "running"}


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "tomato-ai-gateway"}
