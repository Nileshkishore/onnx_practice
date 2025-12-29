import mlflow
from mlflow.tracking import MlflowClient
import onnxruntime as ort
import numpy as np
import os

 # replace with your MLflow server
EXPERIMENT_NAME = "onnx_demo"
ARTIFACT_PATH = "model/model.onnx"  # must match logging

client = MlflowClient()

# ---------------- Get latest run ----------------
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
if experiment is None:
    raise Exception(f"Experiment '{EXPERIMENT_NAME}' not found.")

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["start_time DESC"],
    max_results=1
)
if not runs:
    raise Exception(f"No runs found for experiment '{EXPERIMENT_NAME}'")

run_id = runs[0].info.run_id
print(f"Using Run ID: {run_id}")



# ---------------- Download ONNX artifact ----------------
dst_dir = os.path.join(os.getcwd(), "downloaded_model")
os.makedirs(dst_dir, exist_ok=True)

local_model_path = client.download_artifacts(
    run_id=run_id,
    path=ARTIFACT_PATH,
    dst_path=dst_dir
)
print(f"Model downloaded to: {local_model_path}")

# ---------------- Prepare input ----------------
# Input must match feature order used during training
input_values = [[5.1, 3.5, 1.4, 0.2]]  # single sample
input_np = np.array(input_values, dtype=np.float32)

# ---------------- Load ONNX model ----------------
session = ort.InferenceSession(local_model_path)

# Validate feature count
num_features = session.get_inputs()[0].shape[1]
if input_np.shape[1] != num_features:
    raise ValueError(f"Input has {input_np.shape[1]} features, expected {num_features}")

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
print(f"Input Name: {input_name}: {input_np}, Output Name: {output_name}")
# ---------------- Run inference ----------------
prediction = session.run([output_name], {input_name: input_np})
print(prediction)
print("Prediction:", prediction[0])
