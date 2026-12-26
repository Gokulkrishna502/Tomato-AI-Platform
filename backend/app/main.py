
import os
import uuid
import numpy as np
import onnxruntime as ort

from io import BytesIO
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.database import get_supabase_client


# --------------------------------
# 1. CREATE FASTAPI APPLICATION
# --------------------------------

app = FastAPI(
    title="Tomato AI Platform",
    description="AI-powered Tomato Disease Detection API",
    version="1.0.0"
)


# --------------------------------
# 2. CORS CONFIGURATION
# --------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------
# 3. LOAD AI MODEL
# --------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
    "Tomato_healthy",
]

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"AI model not found: {MODEL_PATH}"
    )

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("Tomato AI model loaded successfully!")


# --------------------------------
# 4. IMAGE PREPROCESSING
# --------------------------------

async def read_image(file: UploadFile):

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are allowed."
        )

    contents = await file.read()

    if len(contents) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image size must be below 5 MB."
        )

    try:
        image = Image.open(BytesIO(contents))
        image = image.convert("RGB")
        image = image.resize((224, 224))

        return image

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )


# --------------------------------
# 5. HOME ROUTE
# --------------------------------

@app.get("/")
def home():

    return {
        "success": True,
        "message": "Welcome to Tomato AI Platform API"
    }


# --------------------------------
# 6. HEALTH CHECK
# --------------------------------

@app.get("/health")
def health():

    return {
        "success": True,
        "status": "Backend is running",
        "model_loaded": session is not None
    }


# --------------------------------
# 7. TOMATO DISEASE PREDICTION
# --------------------------------

@app.post("/api/predict")
async def predict_disease(file: UploadFile = File(...)):

    image = await read_image(file)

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

    predicted_disease = CLASS_NAMES[predicted_index]

    return {
        "success": True,
        "disease": predicted_disease,
        "confidence": round(confidence, 2),
        "message": "Tomato disease prediction completed."
    }


# --------------------------------
# 8. UPLOAD IMAGE TO SUPABASE
# --------------------------------

@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...)):

    image = await read_image(file)

    try:
        image_buffer = BytesIO()
        image.save(image_buffer, format="PNG")

        image_bytes = image_buffer.getvalue()

        filename = f"{uuid.uuid4()}.png"

        supabase = get_supabase_client()

        supabase.storage.from_("tomato-images").upload(
            filename,
            image_bytes,
            {
                "content-type": "image/png"
            }
        )

        return {
            "success": True,
            "filename": filename,
            "message": "Image uploaded successfully."
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Image upload failed: {str(error)}"
        )
