import mlflow
import mlflow.onnx
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from mlflow.models.signature import infer_signature

# ---------------- MLflow setup ----------------
mlflow.set_experiment("onnx_demo")

# ---------------- Train model ----------------
X, y = load_iris(return_X_y=True)

model = LogisticRegression(max_iter=200)
model.fit(X, y)

# ---------------- Convert to ONNX ----------------
initial_type = [("float_input", FloatTensorType([None, X.shape[1]]))]
onnx_model = convert_sklearn(model, initial_types=initial_type)

# ---------------- Infer signature ----------------
X_sample = X[:2].astype(np.float32)
y_sample = model.predict(X_sample)

signature = infer_signature(X_sample, y_sample)

# ---------------- Log to MLflow ----------------
with mlflow.start_run():
    mlflow.onnx.log_model(
        onnx_model=onnx_model,
        artifact_path="model",
        registered_model_name="iris_onnx_model",
        signature=signature,
        input_example=X_sample,
        pyfunc=False
    )

print("Trained, converted to ONNX, logged to MLflow with signature")
