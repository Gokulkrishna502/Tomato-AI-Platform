
import os
import uuid
import traceback
from io import BytesIO

import numpy as np
import onnxruntime as ort

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.database import get_supabase_client


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

app = FastAPI(
    title="Tomato AI Disease Detection Platform",
    description="AI-powered tomato leaf disease detection",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# MODEL CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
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

BUCKET_NAME = "tomato-images"
MAX_FILE_SIZE = 5 * 1024 * 1024

ALLOWED_TYPES = [
    "image/jpeg",
    "image/png",
    "image/webp"
]


# ==================================================
# LOAD AI MODEL
# ==================================================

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

    print("MODEL LOADING ERROR:", repr(error))


# ==================================================
# SUPABASE CLIENT
# ==================================================

def get_database():

    try:
        client = get_supabase_client()

        if client is None:
            raise RuntimeError("Supabase client is unavailable")

        return client

    except Exception as error:

        print("\n================================")
        print("SUPABASE CONNECTION ERROR")
        print("================================")
        print(type(error).__name__, str(error))
        traceback.print_exc()

        raise HTTPException(
            status_code=503,
            detail="Supabase client initialization failed. Check backend terminal."
        )


# ==================================================
# IMAGE PROCESSING
# ==================================================

async def read_image(file: UploadFile):

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are supported."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail="Image size must be less than 5 MB."
        )

    try:
        image = Image.open(BytesIO(contents))
        image = image.convert("RGB")
        image = image.resize((224, 224))

        return image

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )


# ==================================================
# AI PREDICTION
# ==================================================

def predict_disease(image):

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="AI model is not loaded."
        )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = session.run(
        None,
        {input_name: image_array}
    )[0]

    predicted_index = int(
        np.argmax(predictions[0])
    )

    confidence = float(
        predictions[0][predicted_index] * 100
    )

    disease = CLASS_NAMES[predicted_index]

    return disease, round(confidence, 2)


# ==================================================
# HOME
# ==================================================

@app.get("/")
def home():

    return {
        "success": True,
        "message": "Tomato AI Platform is running."
    }


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
def health():

    return {
        "success": True,
        "status": "Backend is running",
        "model_loaded": session is not None
    }


# ==================================================
# SUPABASE CONNECTION TEST
# ==================================================

@app.get("/api/database-test")
def database_test():

    try:

        print("\nTesting Supabase database connection...")

        supabase = get_database()

        response = (
            supabase
            .table("predictions")
            .select("id")
            .limit(1)
            .execute()
        )

        rows = response.data or []

        print("SUPABASE DATABASE TEST SUCCESSFUL")

        return {
            "success": True,
            "message": "Supabase database connection successful.",
            "table_accessible": True,
            "rows_found": len(rows)
        }

    except HTTPException:
        raise

    except Exception as error:

        print("\n================================")
        print("SUPABASE DATABASE TEST FAILED")
        print("================================")
        print("Error type:", type(error).__name__)
        print("Error message:", str(error))
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                f"Database test failed: "
                f"{type(error).__name__}: {str(error)}"
            )
        )


# ==================================================
# PREDICT AND SAVE HISTORY
# ==================================================

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):

    image = await read_image(file)

    disease, confidence = predict_disease(image)

    history_saved = False

    history_message = (
        "Prediction completed, but history could not be saved."
    )

    try:

        supabase = get_database()

        response = (
            supabase
            .table("predictions")
            .insert({
                "disease": disease,
                "confidence": confidence,
                "image_url": None
            })
            .execute()
        )

        if response.data:

            history_saved = True

            history_message = "Prediction saved successfully."

            print("PREDICTION SAVED TO SUPABASE")

        else:

            print("SUPABASE INSERT RETURNED NO DATA")

    except Exception as error:

        print("\n================================")
        print("SUPABASE PREDICTION SAVE ERROR")
        print("================================")
        print("Error type:", type(error).__name__)
        print("Error message:", str(error))
        traceback.print_exc()

        history_message = (
            "Prediction completed, but database save failed. "
            "Check backend terminal."
        )

    return {
        "success": True,
        "disease": disease,
        "confidence": confidence,
        "message": "Tomato disease prediction completed.",
        "history_saved": history_saved,
        "history_message": history_message
    }


# ==================================================
# UPLOAD IMAGE TO SUPABASE STORAGE
# ==================================================

@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...)):

    image = await read_image(file)

    image_buffer = BytesIO()

    image.save(
        image_buffer,
        format="PNG"
    )

    image_bytes = image_buffer.getvalue()

    file_name = f"{uuid.uuid4()}.png"

    try:

        supabase = get_database()

        supabase.storage.from_(BUCKET_NAME).upload(
            file_name,
            image_bytes,
            {
                "content-type": "image/png",
                "upsert": "false"
            }
        )

        image_url = (
            supabase.storage
            .from_(BUCKET_NAME)
            .get_public_url(file_name)
        )

        return {
            "success": True,
            "message": "Image uploaded successfully.",
            "image_url": image_url
        }

    except HTTPException:
        raise

    except Exception as error:

        print("\n================================")
        print("IMAGE UPLOAD ERROR")
        print("================================")
        print(type(error).__name__, str(error))
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Image upload failed. Check backend terminal."
        )


# ==================================================
# GET PREDICTION HISTORY
# ==================================================

@app.get("/api/history")
def get_prediction_history():

    try:

        supabase = get_database()

        response = (
            supabase
            .table("predictions")
            .select("*")
            .order("created_at", desc=True)
            .limit(50)
            .execute()
        )

        history = response.data or []

        return {
            "success": True,
            "total": len(history),
            "history": history
        }

    except HTTPException:
        raise

    except Exception as error:

        print("\n================================")
        print("HISTORY RETRIEVAL ERROR")
        print("================================")
        print(type(error).__name__, str(error))
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history."
        )
