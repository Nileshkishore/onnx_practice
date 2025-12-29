import mlflow
from mlflow.tracking import MlflowClient
import onnxruntime as ort
import numpy as np
import os

# # ---------------- Config ----------------
# MLFLOW_URI = "http://your-mlflow-host:5000"  # replace with your MLflow server
REGISTERED_MODEL_NAME = "iris_onnx_model"
ARTIFACT_PATH = "model"  # folder inside registered model artifact (matches your logging)
DST_DIR = os.path.join(os.getcwd(), "downloaded_model2")

# mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()

# ---------------- Get latest registered model version ----------------
latest_versions = client.get_latest_versions(REGISTERED_MODEL_NAME, stages=["None", "Production", "Staging"])
if not latest_versions:
    raise Exception(f"No versions found for registered model '{REGISTERED_MODEL_NAME}'")

latest_version = latest_versions[0]  # pick the first (highest version)
print(f"Using Registered Model Version: {latest_version.version}, Stage: {latest_version.current_stage}")

# ---------------- Download model artifact ----------------
os.makedirs(DST_DIR, exist_ok=True)
local_model_path = client.download_artifacts(
    run_id=latest_version.run_id,
    path=ARTIFACT_PATH,
    dst_path=DST_DIR
)
print(f"Model downloaded to: {local_model_path}")

# local_model_path is the folder downloaded from MLflow
onnx_file_path = os.path.join(local_model_path, "model.onnx")  # add the actual file name

# ---------------- Load ONNX Runtime session ----------------
session = ort.InferenceSession(onnx_file_path)

# ---------------- Prepare input ----------------
input_values = [[5.1, 3.5, 1.4, 0.2]]  # single sample
input_np = np.array(input_values, dtype=np.float32)

# Validate feature count
num_features = session.get_inputs()[0].shape[1]
if input_np.shape[1] != num_features:
    raise ValueError(f"Input has {input_np.shape[1]} features, expected {num_features}")

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# ---------------- Run inference ----------------
prediction = session.run([output_name], {input_name: input_np})
print("Prediction:", prediction[0])
