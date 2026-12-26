
import os
from pathlib import Path
from dotenv import load_dotenv

# Backend directory
BACKEND_DIR = Path(__file__).resolve().parents[1]

# Load Supabase environment variables
load_dotenv(BACKEND_DIR / "supa.env")

# Supabase configuration
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SECRET_KEY = os.getenv("SUPABASE_SECRET_KEY")
