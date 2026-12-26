
import os
import uuid
from io import BytesIO

import numpy as np
import onnxruntime as ort

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.database import (
    get_supabase_client,
    save_prediction,
    get_prediction_history as fetch_prediction_history
)

app = FastAPI(
    title="Tomato AI Platform",
    description="AI-powered Tomato Disease Detection",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://localhost:5176",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
        "http://127.0.0.1:5176",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model configuration
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "tomato_disease_model.onnx"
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
    "Tomato_healthy"
]

# Load ONNX model
try:
    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    print("Tomato AI model loaded successfully!")

except Exception as error:
    session = None
    input_name = None
    print("Model loading error:", error)


# Image preprocessing
def read_image(image_bytes):

    try:
        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        image = image.resize((224, 224))

        image_array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        image_array = np.transpose(
            image_array,
            (2, 0, 1)
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        return image_array

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )


# Health endpoint
@app.get("/health")
def health_check():

    return {
        "success": True,
        "status": "Backend is running",
        "model_loaded": session is not None
    }


# Database test
@app.get("/api/database-test")
def database_test():

    try:
        supabase = get_supabase_client()

        response = (
            supabase
            .table("predictions")
            .select("*")
            .limit(1)
            .execute()
        )

        return {
            "success": True,
            "message": "Supabase database connection successful.",
            "table_accessible": True,
            "rows_found": len(response.data)
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# Tomato disease prediction
@app.post("/api/predict")
async def predict_disease(
    file: UploadFile = File(...)
):

    if session is None:
        raise HTTPException(
            status_code=500,
            detail="AI model is not loaded."
        )

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are supported."
        )

    image_bytes = await file.read()

    if len(image_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image size must be below 5 MB."
        )

    image_array = read_image(image_bytes)

    try:

        outputs = session.run(
            None,
            {input_name: image_array}
        )

        predictions = outputs[0][0]

        probabilities = np.exp(
            predictions - np.max(predictions)
        )

        probabilities = probabilities / np.sum(probabilities)

        predicted_index = int(
            np.argmax(probabilities)
        )

        disease = CLASS_NAMES[predicted_index]

        confidence = float(
            probabilities[predicted_index] * 100
        )

        # Save prediction to Supabase
        save_prediction(
            disease=disease,
            confidence=confidence,
            image_url=None
        )

        return {
            "success": True,
            "disease": disease,
            "confidence": round(confidence, 2),
            "message": "Tomato disease prediction completed.",
            "history_saved": True,
            "history_message": "Prediction saved successfully."
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# Prediction history
@app.get("/api/history")
def prediction_history():

    try:

        history = fetch_prediction_history()

        return {
            "success": True,
            "total": len(history),
            "history": history
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# Upload image to Supabase Storage
@app.post("/api/upload-image")
async def upload_image(
    file: UploadFile = File(...)
):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are supported."
        )

    image_bytes = await file.read()

    if len(image_bytes) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image size must be below 5 MB."
        )

    try:

        supabase = get_supabase_client()

        extension = {
            "image/jpeg": "jpg",
            "image/png": "png",
            "image/webp": "webp"
        }[file.content_type]

        filename = f"{uuid.uuid4()}.{extension}"

        response = (
            supabase.storage
            .from_("tomato-images")
            .upload(
                path=filename,
                file=image_bytes,
                file_options={
                    "content-type": file.content_type
                }
            )
        )

        image_url = (
            supabase.storage
            .from_("tomato-images")
            .get_public_url(filename)
        )

        return {
            "success": True,
            "message": "Image uploaded successfully.",
            "image_url": image_url
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
