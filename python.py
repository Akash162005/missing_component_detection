"""
Real-Time Missing Component Detection using Webcam
---------------------------------------------------
Continuous live comparison with golden reference.
Press 's' to capture golden image.
Press 'd' to start continuous detection.
Press 'q' to quit.

Requirements:
    pip install opencv-python numpy matplotlib scikit-image
"""

import cv2
import numpy as np
from skimage.metrics import structural_similarity as compare_ssim


def align_images(template_gray, frame_gray, max_features=500, good_match_percent=0.15):
    orb = cv2.ORB_create(max_features)
    kp1, des1 = orb.detectAndCompute(template_gray, None)
    kp2, des2 = orb.detectAndCompute(frame_gray, None)

    if des1 is None or des2 is None:
        return frame_gray.copy(), np.eye(3)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    num_good = max(4, int(len(matches) * good_match_percent))
    matches = matches[:num_good]

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    if len(pts1) < 4:
        return frame_gray.copy(), np.eye(3)

    h, _ = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    height, width = template_gray.shape
    aligned = cv2.warpPerspective(frame_gray, h, (width, height))
    return aligned, h


def detect_missing(template_gray, frame_gray, blur_ksize=5, thresh=30, min_area=200):
    t_blur = cv2.GaussianBlur(template_gray, (blur_ksize, blur_ksize), 0)
    f_blur = cv2.GaussianBlur(frame_gray, (blur_ksize, blur_ksize), 0)

    diff = cv2.absdiff(t_blur, f_blur)
    _, diff_th = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    diff_clean = cv2.morphologyEx(diff_th, cv2.MORPH_CLOSE, kernel, iterations=2)
    diff_clean = cv2.morphologyEx(diff_clean, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(diff_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:
            bboxes.append(cv2.boundingRect(cnt))
    return bboxes, diff, diff_clean


def compute_ssim(template_gray, frame_gray):
    score, _ = compare_ssim(template_gray, frame_gray, full=True)
    return score


def main():
    cap = cv2.VideoCapture(0)
    print("📷 Press 's' to capture the golden (reference) image.")
    print("Then press 'd' to start continuous defect detection.")
    print("Press 'q' to quit.")

    template_gray = None
    template_color = None
    detecting = False  # Continuous detection flag

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Cannot access webcam.")
            break

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display = frame.copy()
        key = cv2.waitKey(1) & 0xFF

        # Step 1: Capture reference image
        if key == ord('s'):
            template_gray = frame_gray.copy()
            template_color = frame.copy()
            cv2.imwrite("golden_webcam.jpg", template_color)
            print("✅ Captured golden reference image.")

        # Step 2: Toggle continuous detection
        elif key == ord('d'):
            if template_gray is not None:
                detecting = not detecting  # toggle ON/OFF
                print("🔍 Detection mode:", "ON" if detecting else "OFF")
            else:
                print("⚠️ Please capture a golden image first (press 's').")

        # Step 3: Continuous detection mode
        if detecting and template_gray is not None:
            aligned_gray, _ = align_images(template_gray, frame_gray)
            bboxes, diff, diff_mask = detect_missing(template_gray, aligned_gray)

            ssim_score = compute_ssim(template_gray, aligned_gray)
            cv2.putText(display, f"SSIM: {ssim_score:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            for (x, y, w, h) in bboxes:
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(display, "Missing", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Step 4: Show video
        cv2.imshow("Missing Component Detection", display)

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
