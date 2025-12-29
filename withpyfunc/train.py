import mlflow
import mlflow.pyfunc
import onnxruntime as ort
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from mlflow.models.signature import infer_signature

# ---------------- Train sklearn model ----------------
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

# ---------------- Define PyFunc wrapper ----------------
class ONNXWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, onnx_model):
        self.onnx_model = onnx_model
    
    def predict(self, context, model_input):
        session = ort.InferenceSession(self.onnx_model.SerializeToString())
        input_name = session.get_inputs()[0].name
        input_np = model_input.astype(np.float32)
        
        return session.run(None, {input_name: input_np})[0]

# ---------------- Log PyFunc model ----------------
with mlflow.start_run():
    mlflow.pyfunc.log_model(
        artifact_path="onnx_pyfunc_model",
        python_model=ONNXWrapper(onnx_model),
        registered_model_name="iris_onnx_pyfunc",
        signature=signature,
        input_example=X_sample
    )

print("Trained, wrapped in PyFunc, and logged to MLflow")
