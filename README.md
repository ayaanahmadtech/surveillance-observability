
# Surveillance Observability

A self hosted MLOps and computer vision platform for intelligent parking monitoring using existing CCTV infrastructure.

## Why I Built This

Ever had someone park in your private parking space and leave you with nowhere to park for several days, despite the plethora of private parking signs? I definitely have.

Rather than investing in additional cameras or parking sensors, I wanted to see whether my existing analogue CCTV system could be used to intelligently monitor parking availability.

This project combines computer vision, machine learning, observability and DevOps to solve that problem!

## How It Works

The application integrates with a Hikvision CCTV system through its ISAPI interface, retrieving 1080p snapshots of two predefined parking spaces.

Initially, I experimented with YOLO object detection. However, vehicle occlusion caused by fencing and poor nighttime visibility made detection unreliable.

From that I then developed a custom classifier using transfer learning with MobileNetV3 and PyTorch.

A custom image capture and labelling script allows me to build a dataset specific to my (unpredictable!) parking environment. By collecting images across different lighting, weather and parking conditions, the model can be continually improved.

The application then periodically retrieves a CCTV snapshot, processes the parking regions and exposes classification results and application health metrics through a custom Prometheus exporter.

Grafana consumes these metrics and presents a visual representation of the parking spaces, dynamically displaying their occupancy status.

## Architecture

```mermaid
flowchart LR
    A[Hikvision CCTV] --> B[Image Acquisition]
    B --> C[Image Preprocessing]
    C --> D[MobileNetV3 Classifier]
    D --> E[Custom Exporter]
    E --> F[Prometheus]
    F --> G[Grafana]
```

## Features

- Real time parking occupancy monitoring
- Custom vehicle classification
- Configurable parking regions
- Daytime and nighttime inference
- Confidence based prediction rejection
- Camera availability monitoring
- Inference performance monitoring
- Automatic recovery from network failures
- Containerised application deployment
- Automated CI/CD pipelines

## CI/CD

The application is containerised using Docker and deployed alongside Prometheus and Grafana using Docker Compose.

GitHub Actions automatically builds the application, executes automated tests and publishes versioned container images to GitHub Container Registry.

A local deployment script periodically checks for new images, deploys updates and verifies application health, with rollback logic to restore the previous application image if deployment fails.

Model weights are managed independently from application images, allowing the model to be retrained without rebuilding the entire application.

## Automated Alerting

Grafana Alerting integrates with Slack webhooks to deliver real time notifications when issues are detected!

- **Possible unfamiliar vehicle:** Triggers after 10 minutes of
  continuous unrecognised classification.
- **CCTV unavailable:** Triggers after 2 minutes of camera API failure.
- **Recovery notifications:** Sent when an alert condition clears.

Unrecognised classifications currently require manual verification, and attach a link to the dashboard.

## Common Commands

### Collect and label training data:

```bash
python -m ml.capture
```

### Train the model:

```bash
python -m ml.train --train-only
```

### Train with independent date based validation:

```bash
python -m ml.train
```

### Run manual inference:

```bash
python -m ml.predict
```

### Calibrate parking regions:

```bash
python -m app.parking
```

### Start the application stack:

```bash
docker compose up -d
```

### Apply updated model weights:

```bash
docker compose up -d --no-deps --force-recreate exporter
```

### Run automated tests:

```bash
python -m unittest discover -s tests
```

## Future Improvements!

- MLflow experiment tracking and model registry
- Automated model evaluation and deployment
- Dataset versioning
- Model drift monitoring
- Container vulnerability scanning
- Expanded independent model validation
