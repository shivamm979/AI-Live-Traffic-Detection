from ultralytics import YOLO
import cv2
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("traffic.mp4")

if not cap.isOpened():
    print("Cannot open video")
    exit()
vehicle_classes = [2, 3, 5, 7]

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(frame, persist=True, verbose=False)

    for result in results:

        if result.boxes.id is None:
            continue

        boxes = result.boxes

        for box, track_id in zip(boxes, boxes.id):

            class_id = int(box.cls[0])

            if class_id not in vehicle_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            vehicle_id = int(track_id)
            cv2.rectangle(frame,
                          (x1, y1),
                          (x2, y2),
                          (0,255,0),
                          2)

            cv2.putText(frame,
                        f"ID:{vehicle_id}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,0,255),
                        2)

    cv2.imshow("Vehicle Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()