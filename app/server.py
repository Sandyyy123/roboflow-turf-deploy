"""
FastAPI inference server for an RF-DETR (Roboflow) instance-segmentation model.

Single class: artificial turf, on satellite / aerial image tiles.

Runs in two modes:
  - REAL mode  : if a Roboflow inference SDK / local weights are available, it
                 loads the model and runs true segmentation.
  - DEMO mode  : if no model/SDK is present (e.g. fresh clone, no creds), it
                 returns a deterministic mock prediction so the endpoint, the
                 request/response contract, and the Docker image can all be
                 verified end-to-end without GPU or secrets.

The point of this file is a clean, deployable contract: tile in -> turf masks
+ polygons + confidence out. Swap the predictor for SageMaker/Vertex at deploy.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
from typing import List, Optional

try:
    from fastapi import FastAPI, UploadFile, File, HTTPException
    from pydantic import BaseModel
except Exception:  # pragma: no cover - lets the file import for inspection
    FastAPI = None  # type: ignore
    BaseModel = object  # type: ignore


# --------------------------------------------------------------------------- #
# Predictor
# --------------------------------------------------------------------------- #
class TurfPredictor:
    """Wraps the model. Tries Roboflow / local weights, else falls back to demo."""

    CLASS_NAME = "artificial_turf"

    def __init__(self) -> None:
        self.api_key = os.getenv("ROBOFLOW_API_KEY")
        self.model_id = os.getenv("ROBOFLOW_MODEL_ID")  # e.g. "turf-seg/3"
        self._model = self._load_model()

    def _load_model(self):
        # REAL mode: only if both the SDK and credentials are present.
        if not (self.api_key and self.model_id):
            return None
        try:
            from inference_sdk import InferenceHTTPClient  # type: ignore

            client = InferenceHTTPClient(
                api_url="https://detect.roboflow.com", api_key=self.api_key
            )
            return ("roboflow", client)
        except Exception:
            return None

    @property
    def mode(self) -> str:
        return "real" if self._model else "demo"

    def predict(self, image_bytes: bytes, confidence: float = 0.4) -> dict:
        if self._model:
            kind, client = self._model
            result = client.infer(
                io.BytesIO(image_bytes), model_id=self.model_id  # type: ignore
            )
            return self._normalise(result)
        return self._demo_prediction(image_bytes, confidence)

    @staticmethod
    def _normalise(raw: dict) -> dict:
        """Map Roboflow's response into our stable contract."""
        preds = raw.get("predictions", [])
        out = []
        for p in preds:
            out.append(
                {
                    "class": TurfPredictor.CLASS_NAME,
                    "confidence": round(float(p.get("confidence", 0.0)), 4),
                    "polygon": [
                        [pt.get("x"), pt.get("y")] for pt in p.get("points", [])
                    ],
                    "bbox": {
                        "x": p.get("x"),
                        "y": p.get("y"),
                        "w": p.get("width"),
                        "h": p.get("height"),
                    },
                }
            )
        return {"instances": out}

    def _demo_prediction(self, image_bytes: bytes, confidence: float) -> dict:
        """Deterministic mock so the contract is testable without a model."""
        h = hashlib.sha256(image_bytes).hexdigest()
        seed = int(h[:8], 16)
        n = (seed % 3) + 1  # 1..3 fake turf instances
        instances = []
        for i in range(n):
            base = (seed >> (i * 3)) % 200
            conf = 0.55 + ((seed >> i) % 40) / 100.0  # 0.55..0.95
            if conf < confidence:
                continue
            x, y = base, (base * 7) % 256
            instances.append(
                {
                    "class": self.CLASS_NAME,
                    "confidence": round(min(conf, 0.99), 4),
                    "polygon": [
                        [x, y], [x + 60, y], [x + 60, y + 45], [x, y + 45]
                    ],
                    "bbox": {"x": x + 30, "y": y + 22, "w": 60, "h": 45},
                }
            )
        return {"instances": instances}


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
predictor = TurfPredictor()

if FastAPI is not None:
    app = FastAPI(title="RF-DETR Turf Segmentation", version="1.0.0")

    class PredictResponse(BaseModel):  # type: ignore
        mode: str
        class_name: str
        count: int
        instances: list

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "mode": predictor.mode}

    @app.post("/predict", response_model=PredictResponse)
    async def predict(
        file: UploadFile = File(...), confidence: float = 0.4
    ) -> dict:
        if file.content_type and not file.content_type.startswith("image/"):
            raise HTTPException(status_code=415, detail="Expected an image tile.")
        data = await file.read()
        result = predictor.predict(data, confidence=confidence)
        return {
            "mode": predictor.mode,
            "class_name": TurfPredictor.CLASS_NAME,
            "count": len(result["instances"]),
            "instances": result["instances"],
        }


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.server:app", host="0.0.0.0", port=8080, reload=False)
