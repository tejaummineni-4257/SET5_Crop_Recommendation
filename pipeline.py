from prefect import flow, task
from train import load_data, perform_eda, preprocess_data, train_and_evaluate, DATA_PATH

@task(name="Data Loading")
def data_loading(path):
    return load_data(path)

@task(name="Preprocessing")
def preprocessing(df):
    perform_eda(df)
    return preprocess_data(df)

@task(name="Model Training")
def model_training(split_data):
    X_train, X_test, y_train, y_test = split_data
    return train_and_evaluate(
        X_train, X_test, y_train, y_test, use_mlflow=True
    )

@task(name="Model Evaluation")
def model_evaluation(results):
    metrics, best_model = results
    print("Model comparison:", metrics)
    print("Selected model:", best_model)
    return best_model

@flow(name="Crop Recommendation MLOps Pipeline")
def crop_recommendation_pipeline(path=DATA_PATH):
    df = data_loading(path)
    split_data = preprocessing(df)
    results = model_training(split_data)
    return model_evaluation(results)

if __name__ == "__main__":
    crop_recommendation_pipeline()
