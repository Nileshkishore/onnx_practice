# infer_no_mlflow.py
import onnxruntime as ort
import numpy as np

session = ort.InferenceSession("/Users/nileshkishore/Downloads/onnx_practice/model.onnx")

X = np.array([[5.1, 3.5, 1.4, 0.2]], dtype=np.float32)

inputs = {session.get_inputs()[0].name: X}
outputs = session.run(None, inputs)

print("Prediction:", outputs[0])
