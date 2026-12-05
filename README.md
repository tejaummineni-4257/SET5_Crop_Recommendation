# SET 5 - Crop Recommendation MLOps

## Folder structure
- data/ : place set5_crop_recommendation.csv here
- train.py : EDA, preprocessing, two models, evaluation and MLflow
- pipeline.py : Prefect orchestration
- api.py : FastAPI prediction service
- Dockerfile : container configuration
- tests/ : preprocessing and metric tests
- .github/workflows/ml-ci-cd.yml : GitHub Actions CI workflow
- models/ : generated model and metrics
- reports/ : generated plots

## Local setup
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
pip install -r requirements.txt
```

Copy the supplied CSV into `data/` and rename it to `set5_crop_recommendation.csv`.

## Run training and MLflow
```bash
python train.py
mlflow ui --host 127.0.0.1 --port 5000
```
Open http://127.0.0.1:5000

## Run Prefect pipeline
```bash
python pipeline.py
```

## Run API
```bash
uvicorn api:app --reload
```
Open http://127.0.0.1:8000/docs

## Docker
```bash
docker build -t crop-recommendation .
docker run -p 8000:8000 crop-recommendation
```

## Example request body
```json
{
  "nitrogen": 27.78,
  "phosphorus": 66.70,
  "potassium": 70.84,
  "temperature_c": 24.5,
  "rainfall_mm": 85.0,
  "soil_ph": 7.27,
  "humidity_pct": 53.78
}
```

The API returns a `recommended_crop` value. Model metrics are generated from the actual train/test run and should be copied into the lab record only after execution.
