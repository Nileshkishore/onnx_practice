import mlflow.pyfunc
import numpy as np

model_uri = "models:/iris_onnx_pyfunc/latest"
model = mlflow.pyfunc.load_model(model_uri)

X_test = np.array([[5.1, 3.5, 1.4, 0.2]], dtype=np.float32)
pred = model.predict(X_test)
print("Prediction:", pred)
