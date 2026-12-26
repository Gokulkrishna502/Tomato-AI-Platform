
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.database import get_supabase_client


app = FastAPI(
    title="Tomato AI Platform",
    description="AI-powered tomato disease detection platform",
    version="0.2.0",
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


BUCKET_NAME = "tomato-images"
MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


@app.get("/")
def home():
    return {
        "message": "Welcome to Tomato AI Platform",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "tomato-ai-gateway",
    }


@app.post("/api/upload-image")
def upload_tomato_image(file: UploadFile = File(...)):

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are allowed.",
        )

    image_data = file.file.read(MAX_FILE_SIZE + 1)

    if not image_data:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    if len(image_data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 5 MB.",
        )

    extension = ALLOWED_TYPES[file.content_type]
    image_name = f"{uuid.uuid4()}{extension}"

    try:
        supabase = get_supabase_client()

        result = supabase.storage.from_(BUCKET_NAME).upload(
            path=image_name,
            file=image_data,
            file_options={
                "content-type": file.content_type,
                "upsert": "false",
            },
        )

        return {
            "success": True,
            "message": "Tomato image uploaded successfully.",
            "filename": image_name,
            "bucket": BUCKET_NAME,
            "storage_path": image_name,
        }

    except Exception as error:
        print("Supabase upload error:", error)

        raise HTTPException(
            status_code=500,
            detail="Image upload failed. Check backend logs.",
        )

    finally:
        file.file.close()
