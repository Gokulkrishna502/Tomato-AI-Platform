from supabase import Client, create_client
from app.config import SUPABASE_SECRET_KEY, SUPABASE_URL


def get_supabase_client() -> Client:
    """Create a Supabase client using server-side credentials."""
    if not SUPABASE_URL or not SUPABASE_SECRET_KEY:
        raise RuntimeError(
            "Supabase configuration is missing. "
            "Create backend/.env using backend/.env.example."
        )
    return create_client(SUPABASE_URL, SUPABASE_SECRET_KEY)
