import cv2
import torch
import time
import requests
import numpy as np
import os

from pathlib import Path
from PIL import Image
from getpass import getpass
from torch import nn
from torchvision import models
from requests.auth import HTTPDigestAuth
from prometheus_client import start_http_server, Gauge, Counter

from app.parking import crop_spaces
from app.preprocessing import transform



INTERVAL = 30
CONFIDENCE_THRESHOLD = 0.75

URL = os.environ["CCTV_URL"]

# Prometheus metrics

parking_occupied = Gauge(
    "parking_space_occupied",
    "Experimental parking occupancy: -1 unknown, 0 empty, 1 occupied",
    ["space"]
)

prediction_confidence = Gauge(
    "parking_prediction_confidence",
    "Model prediction confidence",
    ["space"]
)

vehicle_prediction = Gauge(
    "parking_vehicle_prediction",
    "Current predicted vehicle",
    ["space", "vehicle"]
)

camera_up = Gauge(
    "surveillance_camera_up",
    "Camera snapshot API availability"
)

inference_up = Gauge(
    "surveillance_inference_up",
    "Latest inference success"
)

inference_duration = Gauge(
    "surveillance_inference_duration_seconds",
    "Inference cycle processing time"
)

last_success = Gauge(
    "surveillance_last_success_timestamp_seconds",
    "Timestamp of last successful inference"
)

inference_errors = Counter(
    "surveillance_inference_errors_total",
    "Total failed inference cycles"
)

model_has_empty_class = Gauge(
    "surveillance_model_has_empty_class",
    "Whether the model supports empty-space classification"
)


# Load our trained model

checkpoint = torch.load(
    "parking_model.pth",
    map_location="cpu",
    weights_only=True
)

classes = checkpoint["classes"]

model = models.mobilenet_v3_small(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    len(classes)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

model_has_empty_class.set(int("empty" in classes))

vehicle_labels = sorted(set(classes + ["unknown"]))


def update_vehicle_metric(space, vehicle):

    for label in vehicle_labels:

        vehicle_prediction.labels(
            space=space,
            vehicle=label
        ).set(int(label == vehicle))


def mark_unknown():

    for space in ["space1", "space2"]:

        parking_occupied.labels(space=space).set(-1)

        prediction_confidence.labels(
            space=space
        ).set(float("nan"))

        update_vehicle_metric(space, "unknown")


def run_inference():

    response = session.get(URL, timeout=10)
    response.raise_for_status()

    image = cv2.imdecode(
        np.frombuffer(response.content, np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise RuntimeError("Invalid CCTV snapshot")

    camera_up.set(1)

    spaces = crop_spaces(image)

    if set(spaces) != {"space1", "space2"}:
        raise RuntimeError("Invalid parking zone configuration")

    for space, crop in spaces.items():

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        tensor = transform(
            Image.fromarray(rgb)
        ).unsqueeze(0)

        with torch.inference_mode():

            output = model(tensor)

            probabilities = torch.softmax(output, dim=1)

            confidence, prediction = probabilities.max(1)

        score = confidence.item()
        vehicle = classes[prediction.item()]

        if score < CONFIDENCE_THRESHOLD:

            vehicle = "unknown"
            occupied = -1

        elif vehicle == "empty":

            occupied = 0

        else:

            # Experimental occupancy assumption until
            # the model is trained with empty-space images.
            occupied = 1

        parking_occupied.labels(
            space=space
        ).set(occupied)

        prediction_confidence.labels(
            space=space
        ).set(score)

        update_vehicle_metric(space, vehicle)

        print(
            f"{space}: {vehicle.upper()} | "
            f"Confidence: {score * 100:.2f}% | "
            f"Occupied: {occupied}"
        )


if __name__ == "__main__":

    password = Path(
        "/run/secrets/cctv_password"
    ).read_text(encoding="utf-8-sig").rstrip("\r\n")

    session = requests.Session()
    session.auth = HTTPDigestAuth("admin", password)

    mark_unknown()

    start_http_server(8000, addr="0.0.0.0")

    print("Surveillance Observability started!")
    print("Metrics available at http://localhost:8000/metrics")

    if "empty" not in classes:
        print("WARNING: Occupancy predictions are experimental.")

    try:

        while True:

            start = time.monotonic()

            try:

                run_inference()

                inference_up.set(1)
                last_success.set(time.time())

            except requests.exceptions.HTTPError as error:

                camera_up.set(0)
                inference_up.set(0)
                inference_errors.inc()
                mark_unknown()

                print(f"HTTP error: {error}")

                if error.response.status_code == 401:
                    print("Authentication failed. Stopping.")
                    break

            except requests.exceptions.RequestException as error:

                camera_up.set(0)
                inference_up.set(0)
                inference_errors.inc()
                mark_unknown()

                print(f"Connection failed: {error}")

            except Exception as error:

                inference_up.set(0)
                inference_errors.inc()
                mark_unknown()

                print(f"Inference failed: {error}")

            duration = time.monotonic() - start

            inference_duration.set(duration)

            print(f"Cycle completed in {duration:.2f}s\n")

            time.sleep(max(0, INTERVAL - duration))

    except KeyboardInterrupt:

        print("\nExporter stopped.")

    finally:

        session.close()