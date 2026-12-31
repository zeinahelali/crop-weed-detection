"""MLflow wrapper so a YOLO detector can be logged and registered as an MLflow model.

MLflow has no built-in "flavour" for Ultralytics, so we wrap the weights file in a
small pyfunc model. Loading `models:/crop-weed-detector@champion` then returns an
object whose predict() takes a table of image paths and returns one row per box.
"""

from __future__ import annotations

import mlflow
import pandas as pd


class YoloDetector(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from ultralytics import YOLO

        self.weights_path = context.artifacts["weights"]
        self.model = YOLO(self.weights_path)

    def predict(self, context, model_input, params=None):
        conf = (params or {}).get("conf", 0.25)
        rows = []
        for image_path in model_input["image_path"]:
            result = self.model.predict(image_path, conf=conf, verbose=False)[0]
            names = result.names
            for box, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
                rows.append(
                    {
                        "image_path": image_path,
                        "class": names[int(cls)],
                        "confidence": float(score),
                        "x1": box[0],
                        "y1": box[1],
                        "x2": box[2],
                        "y2": box[3],
                    }
                )
        return pd.DataFrame(rows, columns=["image_path", "class", "confidence", "x1", "y1", "x2", "y2"])


def model_signature():
    """Input: a table with an image_path column. Output: one row per detected box."""
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, ParamSchema, ParamSpec, Schema

    outputs = [ColSpec("string", "image_path"), ColSpec("string", "class"), ColSpec("double", "confidence")]
    outputs += [ColSpec("double", c) for c in ("x1", "y1", "x2", "y2")]
    return ModelSignature(
        inputs=Schema([ColSpec("string", "image_path")]),
        outputs=Schema(outputs),
        params=ParamSchema([ParamSpec("conf", "double", 0.25)]),
    )


def load_registered_yolo(model_uri: str):
    """Load a registered model (e.g. 'models:/crop-weed-detector@champion') as a YOLO object."""
    pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    wrapper = pyfunc_model.unwrap_python_model()
    return wrapper.model, wrapper.weights_path
