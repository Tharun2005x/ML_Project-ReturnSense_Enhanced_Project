# E-Commerce Product Return Prediction System

CSB305 Machine Learning Fundamentals – CA4.

## Dataset supplied in this project
- `dataset/train.csv`: 200,000 labelled records; target is `returned`.
- `dataset/test.csv`: 50,000 records without the target column.
- `dataset/sample_submission.csv`: Kaggle submission template.

Target: `returned` (0 = No Return, 1 = Return). `order_id` is an identifier and is excluded from model features.

## ReturnSense 2.0 interface
The React application is organised as an operations-style intelligence workspace:
- Overview dashboard with project pipeline, dataset/model summary and browser-session activity
- Prediction Studio connected to the live FastAPI `/predict` endpoint
- Model Selection Lab with validation leaderboard, metric sorting, search and full comparison matrix
- Feature Insights using the training workflow's permutation-importance output
- Evaluation Centre showing untouched test metrics, confusion-matrix counts and cross-validation summary
- Batch & History for CSV scoring, CSV export and local browser prediction history

The Model Selection page compares validation results. It does not silently swap the deployed estimator. The production API always loads `models/model_pipeline.joblib`, selected by the training workflow.

## Project requirements covered
- Data inspection, cleaning, EDA and feature engineering/data validation
- Train/validation/test split with fixed random state and leakage-safe preprocessing
- Baseline and four individual ML algorithms
- Random Forest, AdaBoost, Gradient Boosting, Extra Trees and soft Voting ensemble
- Cross-validation and RandomizedSearchCV
- Accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix
- Prediction disagreement, permutation importance and error analysis
- Complete fitted preprocessing + estimator pipeline saved as `models/model_pipeline.joblib`
- FastAPI `/health` and `/predict`; React frontend calls the actual API

## 1. Open in VS Code
Extract the ZIP and open the `Ecommerce-Return-Prediction` folder in VS Code.

## 2. Create Python environment (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Train the ML pipeline
From the project root:
```powershell
python train_model.py
```
Training can take several minutes. It creates `models/model_pipeline.joblib`, `models/model_metadata.json`, and charts/analysis files in `documentation/`.

You can also open `notebooks/final_ml_project.ipynb` in VS Code and run the notebook cells from top to bottom. The notebook contains the complete workflow and experiments. Run the training script first if you want the API to be available quickly.

## 4. Start backend
Open a VS Code terminal from the project root:
```powershell
cd backend
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```
Check `http://127.0.0.1:8000/health` and API docs at `http://127.0.0.1:8000/docs`.

Additional dashboard endpoints:
- `GET /project-summary` — selected model, test metrics, CV, confusion matrix and dataset split summary
- `GET /model-comparison` — validation comparison table exported by training
- `GET /feature-importance` — permutation feature importance

## 5. Start frontend
Open a SECOND VS Code terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open the local URL printed by Vite (normally `http://localhost:5173`).

## 6. Test
Enter order details and click **Predict return risk**. The frontend sends the form to `POST http://127.0.0.1:8000/predict`; the API loads the saved joblib pipeline and returns the real prediction and probability.

## Notes
- Train, validation and test partitions are created from the labelled training file. The provided unlabeled `test.csv` is not used to evaluate model quality.
- Invalid numeric values are converted to missing for specified domain checks and imputed within the training pipeline.
- Review actual notebook/script outputs before writing your final report; do not claim a metric until your own run produces it.
- Dataset predictions are estimates and should not be used as a sole basis for customer decisions.
