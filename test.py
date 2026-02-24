import cv2
from ultralytics import YOLO
import os
import random
def sharpen_image(image):
    blurred = cv2.GaussianBlur(image, (5, 5), 1.5)

    # Trừ ảnh mờ từ ảnh gốc để tạo ảnh nét
    sharpened = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)

    return sharpened

def test_image_class(image_path, model):

    # Hàm tạo màu ngẫu nhiên
    fixed_colors = {
        # 'alligator crack': (255, 120, 120),
        # 'block crack': (255, 0, 255),
        # 'concrete crack': (255, 0, 255),
        # 'edge crack': (255, 255, 0),
        # 'longitudinal crack': (255, 120, 120),
        'pothole': (255, 120, 120),
        # 'stripping': (255, 120, 120)
    }

    # Số lượng lớp bạn có
    label_fruits = [
                    # 'alligator crack', 'block crack', 'concrete crack', 'edge crack', 'longitudinal crack',
                    'pothole',
                    # 'stripping'
                    ]
    num_classes = len(label_fruits)

    # Tạo từ điển màu sắc cho từng lớp
    colors = {i: fixed_colors[label_fruits[i]] for i in range(num_classes)}

    # Load the image
    img = cv2.imread(image_path)

    # img = sharpen_image(img)

    # Run inference on the image
    results = model.predict(source=img)  # Do not use 'show=True' here, manually show the image after processing


    for result in results:
        # Extract bounding boxes, class ids, and confidence scores
        boxes = result.boxes.xyxy  # Get the bounding box coordinates (x1, y1, x2, y2)
        scores = result.boxes.conf  # Get the confidence scores
        class_ids = result.boxes.cls  # Get the class IDs

        for box, score, cls in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = map(int, box)  # Convert coordinates to integers
            label = f"{model.names[int(cls)]}: {score:.2f}"
            print(label)


            # Select color for the class
            color = colors.get(int(cls), (255, 255, 255))  # Default color is white if class ID is not in colors

            # Draw the bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Save the image with bounding boxes
    output_path = f"{os.path.splitext(image_path)[0]}_pred_vi.jpg"
    cv2.imwrite(output_path, img)
    print(f"Inference complete, output saved as: {output_path}")

    # Display the image with bounding boxes
    cv2.imshow("Detected Image", img)

    # Wait until 'q' is pressed to close the image window
    while True:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()  # Close the image window

# def test_video(video_path, yolo_person_bike, yolo_helmet):
#
#     colors = {
#         0: (0, 255, 0),  # Class 0 - Green (person on bike with helmet)
#         1: (0, 0, 255),  # Class 1 - Red (person on bike without helmet)
#     }
#
#     # Open the video file
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print("Error: Could not open video.")
#         return
#
#     # Get video information
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     fps = int(cap.get(cv2.CAP_PROP_FPS))
#     output_path = f"{os.path.splitext(video_path)[0]}_output.avi"
#
#     # Define the codec and create VideoWriter object
#     fourcc = cv2.VideoWriter_fourcc(*'XVID')
#     out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
#
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#
#         # Step 1: Detect person-on-bike using YOLO
#         results_person_bike = yolo_person_bike.predict(frame)[0]
#
#         for result in results_person_bike.boxes.data.tolist():
#             x1, y1, x2, y2, conf, cls = result
#             if int(cls) == 0:  # Assuming class 0 is 'person on bike'
#                 # Initialize helmet status as False
#                 helmet_detected = False
#
#                 # Step 2: Crop the head region (upper 1/3 of the person-on-bike bounding box)
#                 head_region_y1 = int(y1)
#                 head_region_y2 = int(y1 + (y2 - y1) / 3)
#                 head_region = frame[head_region_y1:head_region_y2, int(x1):int(x2)]
#
#                 # cv2.imshow('Helmet Detection', head_region)
#                 # cv2.waitKey(0)
#
#                 # Step 3: Detect helmet in the head region
#                 results_helmet = yolo_helmet.predict(head_region)[0]
#
#                 # Check if a helmet is detected
#                 helmet_detected = True  # Assume no helmet initially
#                 for h_result in results_helmet.boxes.data.tolist():
#                     h_x1, h_y1, h_x2, h_y2, h_conf, h_cls = h_result
#                     # Draw helmet bounding box on the original frame (adjust to global coordinates
#                     if int(h_cls) == 1:  # Assuming class 0 is 'helmet'
#                         helmet_detected = False
#                         color = colors[1]
#                         cv2.rectangle(frame, (int(x1) + int(h_x1), head_region_y1 + int(h_y1)),
#                                       (int(x1) + int(h_x2), head_region_y1 + int(h_y2)), color, 2)
#                     else:
#                         color = colors[0]
#                         cv2.rectangle(frame, (int(x1) + int(h_x1), head_region_y1 + int(h_y1)),
#                                       (int(x1) + int(h_x2), head_region_y1 + int(h_y2)), color, 2)
#
#                 # Step 4: Annotate frame with results
#                 if len(results_helmet.boxes.data) == 0:  # If no helmet is detected at all
#                     color = (255, 0, 0)  # Blue color in BGR format
#                     label = "haven't Detected"
#                 else:
#                     color = colors[0] if helmet_detected else colors[1]  # Green if helmet, Red if no helmet
#                     label = "Helmet" if helmet_detected else "No Helmet"
#
#                 # # Draw the bounding box for person-on-bike and add label
#                 # cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
#                 # cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
#
#         # Write the frame to the output video
#         out.write(frame)
#
#         # Display the frame (optional)
#         cv2.imshow('Helmet Detection', frame)
#         if cv2.waitKey(1) & 0xFF == ord('q'):
#             break
#
#     # Release everything if job is finished
#     cap.release()
#     out.release()
#     cv2.destroyAllWindows()
#     print(f"Inference complete, output saved as: {output_path}")

if __name__ == "__main__":

    # Load the trained modelp
    yolov11 = YOLO("my_pr/road_2_2/weights/best.pt")

    # Provide the path to the image you want to test
    # image_path = "dataset_2/valid/images/valid-1727-_jpg.rf.dbda74b7882169085a1932036d8a7420.jpg"
    image_path = "test_2.jpeg"

    test_image_class(image_path, yolov11)