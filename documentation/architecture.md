# Application Architecture

```text
Dataset (train.csv)
       |
       v
Jupyter Notebook / train_model.py
       |
       v
Preprocessing + selected ML estimator
       |
       v
models/model_pipeline.joblib
       |
       v
FastAPI POST /predict  <--- React form
       |
       v
JSON prediction + return probability
       |
       v
React result panel
```

The backend loads the saved pipeline once at startup. It does not retrain for each request.
