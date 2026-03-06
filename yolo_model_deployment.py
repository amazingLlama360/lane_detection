import cv2
from ultralytics import YOLO
import os

model_path = "last.pt"
if not os.path.exists(model_path):
    print(f"Error: Model weights not found at {model_path}")
    exit(1)

model = YOLO(model_path)

image_path = "intersection_test.jpg"

results = model.predict(source=image_path, conf=0.25)

for result in results:
    annotated_frame = result.plot()

    output_path = "pothole_detection_result.jpg"
    cv2.imwrite(output_path, annotated_frame)
    print(f"Annotated image saved to {output_path}")

    cv2.imshow("Pothole Detection", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

