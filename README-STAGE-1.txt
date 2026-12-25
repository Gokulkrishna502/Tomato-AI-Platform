TOMATO AI PLATFORM — STAGE 1

1. Extract this ZIP into your existing Tomato-AI-Platform folder.
2. Open a VS Code terminal in the backend folder.
3. Create a virtual environment:
   python -m venv .venv
4. Activate it in PowerShell:
   .\.venv\Scripts\Activate.ps1
5. Install packages:
   pip install -r requirements.txt
6. Copy .env.example to .env inside backend.
7. Edit backend/.env with your Supabase Project URL and server-side secret key.
8. Start the API from the backend folder:
   uvicorn app.main:app --reload
9. Test these addresses in your browser:
   http://127.0.0.1:8000/
   http://127.0.0.1:8000/health
   http://127.0.0.1:8000/docs

SECURITY:
- Never upload backend/.env to GitHub.
- Never put the Supabase secret/service-role key in frontend code.
- Never share secret keys in screenshots or chat.
- The Supabase helper is prepared, but actual database connectivity will be tested in Stage 2.
