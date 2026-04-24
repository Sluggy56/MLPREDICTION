# Customer Churn Prediction Project

An end-to-end Machine Learning project to predict customer churn using Ensemble models (Random Forest, Gradient Boosting, XGBoost). It features a Python/FastAPI backend for model serving and a visually immersive React 3D frontend using React Three Fiber.

## Prerequisites
- **Python 3.8+** (for the backend)
- **Node.js v18+** (for the frontend)
- **Kaggle Account** (to download the dataset)

---

## Step 1: Download the Kaggle Dataset

1. Go to your [Kaggle Account Settings](https://www.kaggle.com/settings).
2. Under the **API** section, click **Create New Token** to download a `kaggle.json` file.
3. Move the `kaggle.json` file into your user profile's `.kaggle` directory (e.g., `C:\Users\<YourUsername>\.kaggle\kaggle.json`).

---

## Step 2: Set Up the Backend

The backend handles the data, trains the machine learning models, and runs the FastAPI server.

1. Open a terminal and navigate to the backend directory:
   ```powershell
   cd backend
   ```
2. Create and activate a Python virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. Install the required Python packages:
   ```powershell
   pip install -r requirements.txt
   ```
4. Download the dataset from Kaggle:
   ```powershell
   python src\download_data.py
   ```
5. Train the Machine Learning models (this will generate the models and ROC curves):
   ```powershell
   python src\train_models.py
   ```
6. Start the FastAPI backend server:
   ```powershell
   uvicorn main_api:app --reload --port 8000
   ```
   *Keep this terminal running.*

---

## Step 3: Set Up the Frontend

The frontend is a Vite + React application with 3D graphics and animations.

1. Open a **new terminal window** and navigate to the frontend directory:
   ```powershell
   cd frontend
   ```
2. Install the necessary Node packages (React, Three.js, Framer Motion, Axios):
   ```powershell
   npm install
   ```
3. Start the Vite development server:
   ```powershell
   npm run dev
   ```
4. Open your web browser and navigate to `http://localhost:5173`. 

*You can now interact with the 3D application and test out churn predictions!*
