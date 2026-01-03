# End-to-End MLOps Pipeline with Training, Continuous Deployment, and Inference

This repository demonstrates a fully functional end-to-end MLOps workflow implemented using ZenML and MLflow.  
The project covers data ingestion, preprocessing, model training, evaluation, continuous deployment, and live inference, all orchestrated through reproducible and traceable pipelines.

The goal of this project is to showcase a production-style machine learning system where models are automatically trained, evaluated, deployed, and served for inference with proper experiment tracking and orchestration.

## Project Overview

The system is composed of three tightly integrated pipelines.

The training pipeline is responsible for data ingestion, data cleaning, feature splitting, model training, and evaluation.

The continuous deployment pipeline automatically deploys the trained model using MLflow once the evaluation metrics satisfy the deployment criteria.

The inference pipeline dynamically loads the deployed model service and performs predictions on new, unseen input data.

All pipelines have been executed successfully and are tracked through the ZenML dashboard, demonstrating a complete and functional end-to-end MLOps workflow.

## MLOps Stack Configuration

The project uses a ZenML stack configured with MLflow as the experiment tracker and model deployer.

The active stack configuration shown below confirms that MLflow is correctly integrated and actively used for experiment tracking and deployment.

![ZenML Stack Configuration](./Backend_Working_Proof/11.png)

## Training Pipeline Execution Evidence

The training pipeline performs data ingestion, preprocessing, splitting into training and test sets, model training, and evaluation using metrics such as RMSE and R² score.

Multiple successful training runs are visible in the ZenML dashboard, demonstrating reproducibility, caching of intermediate steps, and consistent execution behavior.

A completed training pipeline run with all steps executed successfully is shown below.

![Training Pipeline Execution](./Backend_Working_Proof/1.png)

Another successful training pipeline execution using cached preprocessing steps and fresh model training is shown below.

![Training Pipeline with Caching](./Backend_Working_Proof/4.png)

## Continuous Deployment Pipeline Evidence

The continuous deployment pipeline automatically triggers model deployment after successful training and evaluation.

The pipeline logs clearly show the execution of data ingestion, cleaning, training, evaluation, deployment trigger, and MLflow model deployer steps.

This confirms that the trained model is successfully deployed as a service when deployment conditions are satisfied.

![Continuous Deployment Pipeline](./Backend_Working_Proof/Continous.png)

## Inference Pipeline Evidence

The inference pipeline dynamically loads the deployed MLflow model service and performs predictions on new input data.

The prediction service loader, dynamic importer, and predictor steps execute successfully, producing a final prediction output.

![Inference Pipeline Execution](./Backend_Working_Proof/Inference.png)

Another successful inference pipeline run confirms consistent and repeatable prediction behavior.

![Inference Pipeline Rerun](./Backend_Working_Proof/3.png)

## Pipeline Runs History

The ZenML runs dashboard shows multiple successful executions of training, deployment, and inference pipelines over time.

This demonstrates pipeline stability, repeatability, and readiness for production workflows.

![Pipeline Runs History](./Backend_Working_Proof/reruns.png)

## Final Note

This repository focuses on demonstrating practical, working MLOps implementation with real execution evidence rather than theoretical code alone.

All screenshots included in this README are captured directly from successful pipeline runs, ensuring transparency, correctness, and credibility of the system.
