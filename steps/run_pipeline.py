from pipelines.training_pipeline import train_pipeline
from zenml.client import Client


if __name__ == "__main__":
    # Print the MLflow tracking URI from the active stack
    tracking_uri = Client().active_stack.experiment_tracker.get_tracking_uri()
    print(f"MLflow tracking URI: {tracking_uri}")

    # Run the training pipeline
    train_pipeline(
        data_path="/mnt/c/Users/rugve/Downloads/MLOps/data/olist_customers_dataset.csv"
    )
