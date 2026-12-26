
import os
import io
import numpy as np
import onnxruntime as ort

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.database import save_prediction, get_prediction_history


# --------------------------------
# APPLICATION SETUP
# --------------------------------

app = FastAPI(
    title="Tomato AI Disease Detection API",
    description="AI-powered tomato leaf disease detection platform",
    version="1.0.0"
)

# CORS CONFIGURATION
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://localhost:5176",
        "http://localhost:5177",
        "http://localhost:5178",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
        "http://127.0.0.1:5176",
        "http://127.0.0.1:5177",
        "http://127.0.0.1:5178",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------
# ONNX MODEL CONFIGURATION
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
    "Tomato_healthy"
]

try:
    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape

    print("Tomato AI model loaded successfully!")
    print("Model input shape:", input_shape)

except Exception as e:
    session = None
    input_name = None
    input_shape = None
    print("Model loading error:", str(e))


# --------------------------------
# IMAGE PREPROCESSING
# --------------------------------

def preprocess_image(image_bytes):

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image = image.resize((224, 224))

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = image_array / 255.0

        if input_shape and len(input_shape) == 4:

            if input_shape[-1] == 3:
                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

            elif input_shape[1] == 3:
                image_array = np.transpose(
                    image_array,
                    (2, 0, 1)
                )

                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

        return image_array

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Image processing failed: {str(e)}"
        )


# --------------------------------
# HEALTH CHECK
# --------------------------------

@app.get("/")
def root():
    return {
        "success": True,
        "message": "Tomato AI Disease Detection API is running"
    }


@app.get("/health")
def health():
    return {
        "success": True,
        "model_loaded": session is not None,
        "message": "Backend is healthy"
    }


# --------------------------------
# DATABASE TEST
# --------------------------------

@app.get("/api/database-test")
def database_test():

    try:
        history = get_prediction_history()

        return {
            "success": True,
            "message": "Database connected successfully",
            "total_records": len(history)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------
# TOMATO DISEASE PREDICTION
# --------------------------------

@app.post("/api/predict")
async def predict_disease(
    file: UploadFile = File(...)
):

    if session is None:
        raise HTTPException(
            status_code=500,
            detail="AI model is not loaded"
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image"
        )

    try:

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        image_array = preprocess_image(image_bytes)

        outputs = session.run(
            None,
            {input_name: image_array}
        )

        predictions = np.asarray(
            outputs[0][0],
            dtype=np.float64
        )

        # Preserve the existing logits-to-probabilities approach.
        # Verify the model's output format before changing this.
        exp_values = np.exp(
            predictions - np.max(predictions)
        )

        probabilities = (
            exp_values / np.sum(exp_values)
        )

        predicted_index = int(
            np.argmax(probabilities)
        )

        disease = CLASS_NAMES[predicted_index]

        confidence = float(
            probabilities[predicted_index] * 100
        )

        saved_data = save_prediction(
            disease=disease,
            confidence=confidence,
            image_url=None
        )

        return {
            "success": True,
            "disease": disease,
            "confidence": round(confidence, 2),
            "message": "Tomato disease prediction completed.",
            "history_saved": bool(saved_data),
            "history_message": "Prediction saved successfully."
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# --------------------------------
# PREDICTION HISTORY
# --------------------------------

@app.get("/api/history")
def prediction_history():

    try:

        history = get_prediction_history()

        return {
            "success": True,
            "total": len(history),
            "history": history
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve history: {str(e)}"
        )


# --------------------------------
# IMAGE UPLOAD ENDPOINT
# --------------------------------

@app.post("/api/upload-image")
async def upload_image(
    file: UploadFile = File(...)
):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    return {
        "success": True,
        "filename": file.filename,
        "message": "Image received successfully"
    }
