# 🩺 GlucoGuard AI - Diabetes Risk Prediction System

![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Framework](https://img.shields.io/badge/framework-Flask%203.0%2B-green.svg)
![ML Library](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)
![Live App](https://img.shields.io/badge/Live%20Demo-Online-success.svg)

> 🚀 **Live Production Deployment**: [https://diabetic-prediction-y2qs.onrender.com/](https://diabetic-prediction-y2qs.onrender.com/)

GlucoGuard AI is a production-ready **Flask + Machine Learning Web Application** that predicts a patient's risk of diabetes based on key clinical metrics. Built with a trained **Logistic Regression** model and **StandardScaler** preprocessor, the application features a modern glassmorphic web UI, a REST API, health monitoring endpoints, and seamless deployment configuration for **Render**.

---

## 🌟 Key Features

* **Machine Learning Classification**: Trained on clinical parameters (Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age) to classify diabetes risk.
* **Modern Web Interface**: Responsive UI with a progress bar for probability scores, error validation, and quick-fill sample data for rapid testing.
* **Robust POST/Redirect/GET (PRG) Pattern**: Prevents browser form resubmission prompts ("Confirm Form Resubmission") on page refresh (F5 / Ctrl+R) and provides a clean `Check Again` resetting flow.
* **Dual Request Handling**:
  * Web Form Submissions: Renders interactive HTML result cards.
  * JSON REST API (`POST /predict`): Returns structured JSON payloads for external API clients.
* **Production Health Monitoring**: Includes a dedicated `GET /health` endpoint returning service and model initialization status.
* **OS-Independent Architecture**: Built using Python `pathlib.Path` for cross-platform execution on Linux (Render) and Windows.

---

## 🔄 System Architecture & Request Flowchart

The diagram below illustrates the end-to-end request flow using the **POST / Redirect / GET (PRG)** pattern to guarantee zero form resubmission loops and a clean page refresh (F5 / Ctrl+R) experience.

```mermaid
flowchart TD
    A["User Visits Web App (GET /)"] --> B["Flask Server Renders Fresh Index Form"]
    B --> C["User Inputs Clinical Metrics & Submits Form"]
    C --> D["HTTP POST /predict Request"]
    
    D --> E{"Validate Form Data"}
    E --"Invalid Numeric Input"--> F["Render Index Page with Error Alert"]
    E --"Valid Inputs"--> G["Load Model & Scaler via pathlib"]
    
    G --> H["StandardScaler Transforms Input Features"]
    H --> I["LogisticRegression Predicts Risk & Probability"]
    I --> J["Store Prediction Payload in Flask Session"]
    J --> K["HTTP 302 Redirect to /result"]
    
    K --> L["Browser Issues GET /result"]
    L --> M["Flask Pops & Consumes Session Result Data"]
    M --> N["Render Prediction Card & Check Again Button"]
    
    N -->|"F5 / Ctrl+R Refresh"| O["Browser Sends GET /result"]
    O --> P{"Check Flask Session"}
    P --"Session Popped (Empty)"--> Q["302 Redirect to GET /"]
    Q --> B
    
    N -->|"Click Check Again"| Q
```

---

## 📊 Dataset & Machine Learning Pipeline Flowchart

The flowchart below demonstrates data ingestion from `data/diabetes.csv`, preprocessing, feature scaling, model training, and binary model serialization.

```mermaid
flowchart LR
    subgraph Data Layer
        A1["PIMA Indians Dataset (data/diabetes.csv)"] --> A2["Extract Features X (8 Features) & Target y (Outcome)"]
        A2 --> A3["Train/Test Split (80% Train, 20% Test)"]
    end

    subgraph Feature Engineering & Scaling
        A3 --> B1["Fit StandardScaler on Training Data"]
        B1 --> B2["Scale Training & Testing Sets"]
        B1 --> B3["Export Scaler Picked to models/scaler.pkl"]
    end

    subgraph Model Training & Evaluation
        B2 --> C1["Train Logistic Regression Classifier (max_iter=200)"]
        C1 --> C2["Evaluate Model Accuracy & Classification Report"]
        C1 --> C3["Export Trained Model to models/diabetes_model.pkl"]
    end
```

---

## 📁 Project Directory Structure

```text
diabetic-prediction/
├── app.py                      # Main Flask application & route handlers (WSGI entry point)
├── requirements.txt            # Production dependencies (Flask, Gunicorn, Scikit-Learn, etc.)
├── render.yaml                 # Render Blueprint configuration file
├── runtime.txt                 # Python runtime version specifier for Render (python-3.11.9)
├── .env.example                # Template for environment variable configurations
├── .gitignore                  # Git exclusion rules for temporary files & virtual environments
├── README.md                   # Complete project documentation with Mermaid flowcharts
├── models/
│   ├── diabetes_model.pkl      # Trained Logistic Regression classification model
│   └── scaler.pkl              # Fitted StandardScaler preprocessing object
├── src/
│   ├── data_preprocessing.py   # Dataset loader and scaling utility module
│   ├── predict.py              # CLI model prediction pipeline script
│   └── train_model.py          # Model training and serialization script
├── data/
│   └── diabetes.csv            # PIMA Indians Diabetes Dataset
├── notebooks/
│   └── EDA.ipynb               # Exploratory Data Analysis Jupyter Notebook
├── static/
│   └── style.css               # Modern glassmorphism stylesheet & visual design system
└── templates/
    └── index.html              # Main HTML5 web interface template
```

---

## 🚀 How to Run Locally

### Prerequisites
* **Python 3.10+**
* **Git**

### Step 1: Clone the Repository
```bash
git clone https://github.com/majeed74905/diabetic-prediction.git
cd diabetic-prediction
```

### Step 2: Create & Activate Virtual Environment

* **On Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```
* **On macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Flask Application
```bash
python app.py
```

Open your browser and navigate to:
👉 `http://127.0.0.1:5000`

---

## 🧪 Model Training & CLI Prediction

### Retraining the ML Model
If you modify the dataset or hyper-parameters, you can retrain the model and update the serialized `.pkl` files:
```bash
python src/train_model.py
```

### Running CLI Prediction Test
To verify the prediction pipeline directly from the command line:
```bash
python src/predict.py
```

---

## 📡 REST API Documentation

### 1. Health Check Endpoint
* **URL**: `/health`
* **Method**: `GET`
* **Response**:
  ```json
  {
    "model_loaded": true,
    "status": "ok"
  }
  ```

### 2. Diabetes Risk Prediction Endpoint
* **URL**: `/predict`
* **Method**: `POST`
* **Headers**: `Content-Type: application/json`
* **Request Body Example**:
  ```json
  {
    "Pregnancies": 6,
    "Glucose": 148,
    "BloodPressure": 72,
    "SkinThickness": 35,
    "Insulin": 0,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.627,
    "Age": 50
  }
  ```
* **Response Example**:
  ```json
  {
    "is_diabetic": true,
    "prediction": "Diabetic",
    "probability": 77.1,
    "status": "success"
  }
  ```

---

## ☁️ Deployment Guide for Render

This repository is pre-configured for automated deployment to **Render**.

### Step 1: Push Changes to GitHub
Ensure all code and configuration files are pushed to your GitHub repository:
```bash
git add .
git commit -m "Configure production Flask application for Render"
git push origin main
```

### Step 2: Deploy on Render
1. Log in to [Render Dashboard](https://dashboard.render.com/).
2. Click **New +** $\rightarrow$ **Web Service**.
3. Connect your repository: `https://github.com/majeed74905/diabetic-prediction.git`.
4. Configure Web Service settings:
   * **Name**: `diabetic-prediction`
   * **Environment**: `Python 3`
   * **Branch**: `main`
   * **Build Command**: `pip install -r requirements.txt`
   * **Start Command**: `gunicorn app:app`
5. Advanced Settings:
   * **Health Check Path**: `/health`
   * **Environment Variables**:
     * `FLASK_DEBUG` = `false`
     * `SECRET_KEY` = `<your-random-secret-key>`
6. Click **Create Web Service**.

---

## 🔧 Troubleshooting

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| `ModuleNotFoundError` | Package missing from `requirements.txt`. | Run `pip install -r requirements.txt` locally or verify package is listed in `requirements.txt`. |
| `FileNotFoundError` on model pickles | Hardcoded relative directory paths. | Resolved in `app.py` and `src/*.py` using `pathlib.Path(__file__).resolve().parent`. |
| "Confirm Form Resubmission" on F5 | Direct POST rendering without redirect. | Resolved using POST/Redirect/GET (PRG) pattern in `app.py`. |
| Gunicorn launch failure | Incorrect WSGI entry target. | Ensure start command is set to `gunicorn app:app`. |

---

## 📜 License & Credits

* **Dataset**: PIMA Indians Diabetes Database.
* **Developer**: Mohammed Majeed ([@majeed74905](https://github.com/majeed74905))
