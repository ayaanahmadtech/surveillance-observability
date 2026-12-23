import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

image = cv2.imread("camera6.jpg")

height, width = image.shape[:2]

# Focus on the two central parking spaces (my cars)
crop = image[
    int(height * 0.14):int(height * 0.33),
    int(width * 0.38):int(width * 0.76)
]

results = model.predict(
    source=crop,
    conf=0.10,
    imgsz=640,
    classes=[2],
    device="cpu"
)

cv2.imshow("Parking Area", crop)
cv2.imshow("Surveillance Monitoring Car Detection", results[0].plot())

cv2.waitKey(0)
cv2.destroyAllWindows()