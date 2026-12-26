
import os
import uuid
import io

import numpy as np
import onnxruntime as ort

from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.database import get_supabase_client


app = FastAPI(
    title="Tomato AI Platform",
    description="AI-powered tomato disease detection platform",
    version="0.3.0",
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

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "tomato_disease_model.onnx",
)

CLASS_NAMES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name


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
        "ai_model": "loaded",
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

        supabase.storage.from_(BUCKET_NAME).upload(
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


@app.post("/api/predict")
async def predict_tomato_disease(file: UploadFile = File(...)):

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are allowed.",
        )

    image_data = await file.read(MAX_FILE_SIZE + 1)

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

    try:
        image = Image.open(io.BytesIO(image_data))
        image = image.convert("RGB")
        image = image.resize((224, 224))

        image_array = np.asarray(
            image,
            dtype=np.float32,
        )

        image_array = np.expand_dims(image_array, axis=0)

        predictions = session.run(
            None,
            {input_name: image_array},
        )[0]

        probabilities = predictions[0]

        predicted_index = int(np.argmax(probabilities))

        disease_name = CLASS_NAMES[predicted_index]

        confidence = float(probabilities[predicted_index]) * 100

        return {
            "success": True,
            "disease": disease_name,
            "confidence": round(confidence, 2),
            "message": "Tomato disease prediction completed.",
        }

    except Exception as error:
        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check backend logs.",
        )

    finally:
        await file.close()
