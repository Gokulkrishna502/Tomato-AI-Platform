
from supabase import Client, create_client
from app.config import SUPABASE_SECRET_KEY, SUPABASE_URL


def get_supabase_client() -> Client:
    """Create a Supabase client."""

    if not SUPABASE_URL or not SUPABASE_SECRET_KEY:
        raise RuntimeError(
            "Supabase configuration is missing. "
            "Check backend/supa.env."
        )

    return create_client(SUPABASE_URL, SUPABASE_SECRET_KEY)


def save_prediction(
    disease: str,
    confidence: float,
    image_url: str = None
):
    """Save tomato disease prediction to Supabase."""

    try:
        supabase = get_supabase_client()

        prediction_data = {
            "disease": disease,
            "confidence": float(confidence),
            "image_url": image_url
        }

        response = (
            supabase
            .table("predictions")
            .insert(prediction_data)
            .execute()
        )

        return {
            "success": True,
            "message": "Prediction saved successfully.",
            "data": response.data
        }

    except Exception as error:
        return {
            "success": False,
            "message": str(error)
        }
