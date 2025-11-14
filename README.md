# Simple Ridge Regression model served using FastAPI backend and React frontend

# Steps to run for 1st time:

Backend:

cd backend

python -m venv venv
venv/Scripts/activate

pip install -r requirements.txt

python data_gen.py

python train.py

uvicorn main:app --reload

Frontend:

npm create vite@latest

cd frontend

npm run dev