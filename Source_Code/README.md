# Tomato AI Disease Detection Platform

## Project Overview
Tomato AI Disease Detection Platform is a web-based application that uses an ONNX machine learning model to identify possible tomato leaf diseases from uploaded images.

## Technologies Used
- Frontend: React, Vite, HTML, CSS, JavaScript
- Backend: Python, FastAPI
- AI Model: ONNX Runtime
- Database: Supabase PostgreSQL

## Main Features
- Tomato leaf image upload
- AI-based disease prediction
- Prediction confidence display
- Disease descriptions and prevention information
- Prediction history storage and retrieval

## Project Structure
```text
Tomato_AI_Project_Final/
├── Screenshots/
├── Project_Report/
└── Source_Code/
    ├── frontend/
    ├── backend/
    └── README.md
```

## How to Run the Backend
Open PowerShell:

```powershell
cd backend
python -m uvicorn app.main:app --reload --port 8000
```

Backend URL: http://127.0.0.1:8000

API Documentation: http://127.0.0.1:8000/docs

## How to Run the Frontend
Open another PowerShell window:

```powershell
cd frontend
npm run dev
```

Open the local URL displayed by Vite in your browser.

## Database
Supabase PostgreSQL is used to store and retrieve prediction history.

## Important Note
The prediction output is intended for initial screening only. Model accuracy requires separate validation.

## Developed By
Gokulakrishna.N

Department of Electronics and Communication Engineering

V.S.B.Enginnering college, Karur