# train_and_convert.py
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# Data
X, y = load_iris(return_X_y=True)

# Train
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# Convert to ONNX
initial_type = [("float_input", FloatTensorType([None, 4]))]
onnx_model = convert_sklearn(model, initial_types=initial_type)

# Save ONNX locally
with open("model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("ONNX model saved as model.onnx")
