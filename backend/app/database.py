
from supabase import Client, create_client
from app.config import SUPABASE_SECRET_KEY, SUPABASE_URL


def get_supabase_client() -> Client:
    """Create Supabase database connection."""

    if not SUPABASE_URL or not SUPABASE_SECRET_KEY:
        raise RuntimeError("Supabase credentials are missing.")

    return create_client(
        SUPABASE_URL,
        SUPABASE_SECRET_KEY
    )


def save_prediction(
    disease: str,
    confidence: float,
    image_url: str = None
):
    """Save AI prediction into Supabase."""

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

    return response.data


def get_prediction_history():
    """Retrieve previous predictions."""

    supabase = get_supabase_client()

    response = (
        supabase
        .table("predictions")
        .select("*")
        .order("created_at", desc=True)
        .execute()
    )

    return response.data
