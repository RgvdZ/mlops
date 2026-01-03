# import logging

# import pandas as pd
# from zenml import step

# from src.model_dev import LinearRegressionModel
# from sklearn.base import RegressorMixin

# from .config import ModelNameConfig
# @step
# def train_model(
#     X_train: pd.DataFrame,
#     X_test: pd.DataFrame,
#     y_train: pd.DataFrame,
#     y_test: pd.DataFrame,
#     config: ModelNameConfig,
# ) -> RegressorMixin:
#     """
#     Trains the model on the ingested data.

#     Args:
#         X_train: pd.DataFrame
#         X_test: pd.DataFrame
#         y_train: pd.DataFrame
#         y_test: pd.DataFrame
#     """
#     try:
#         model = None

#         if config.model_name == "LinearRegression":
#             model = LinearRegressionModel()
#             trained_model = model.train(X_train, y_train)
#             return trained_model
#         else:
#             raise ValueError(
#                 "Model {} not supported".format(config.model_name)
#             )

#     except Exception as e:
#         logging.error("Error in training model: {}".format(e))
#         raise e






import logging
from typing import Optional

import pandas as pd
from zenml import step
from sklearn.base import RegressorMixin

from src.model_dev import LinearRegressionModel
from .config import ModelNameConfig


import mlflow
from zenml.client import Client

experiment_tracker = Client().active_stack.experiment_tracker

@step(experiment_tracker=experiment_tracker.name)
def train_model(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: Optional[ModelNameConfig] = None,
) -> RegressorMixin:
    """
    Trains the model on the ingested data.

    Args:
        X_train: Training features
        X_test: Test features (kept for future use)
        y_train: Training labels
        y_test: Test labels (kept for future use)
        config: Optional model configuration
    """
    try:
        # Use default config if none is provided
        if config is None:
            config = ModelNameConfig()

        if config.model_name == "LinearRegression":
            mlflow.sklearn.autolog()
            model = LinearRegressionModel()
            trained_model = model.train(X_train, y_train)
            logging.info("Linear Regression model trained successfully")
            return trained_model

        else:
            raise ValueError(f"Model '{config.model_name}' not supported")

    except Exception as e:
        logging.error(f"Error in training model: {e}")
        raise e
