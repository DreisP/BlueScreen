import cv2 as cv
import mediapipe as mp
import time
import numpy as np

# Settings
TOTAL_BLINKS = 0
frame_counter = 0
FONTS = cv.FONT_HERSHEY_SIMPLEX
CLOSED_EYE_RATIO = 9.5  # ratio boven deze waarde = oog dicht

# Landmarks indices (MedaiPipe FaceMesh)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Functions
def euclidean_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def blink_ratio(landmarks, right_indices, left_indices):
    # Left eye
    rh_right = landmarks[right_indices[0]]
    rh_left = landmarks[right_indices[3]]
    rv_top = landmarks[right_indices[1]]
    rv_bottom = landmarks[right_indices[5]]
    # Right eye
    lh_right = landmarks[left_indices[0]]
    lh_left = landmarks[left_indices[3]]
    lv_top = landmarks[left_indices[1]]
    lv_bottom = landmarks[left_indices[5]]

    re_ratio = euclidean_distance(rh_right, rh_left) / euclidean_distance(rv_top, rv_bottom)
    le_ratio = euclidean_distance(lh_right, lh_left) / euclidean_distance(lv_top, lv_bottom)
    return (re_ratio + le_ratio) / 2

# Camera and Mediapipe
camera = cv.VideoCapture(0)
camera.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)

start_time = time.time()
EYE_CLOSED = False  # status van oog

# Main
while True:
    frame_counter += 1
    ret, frame = camera.read()
    if not ret:
        break

    frame = cv.flip(frame, 1)
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        mesh_coords = np.array([[int(p.x * frame.shape[1]), int(p.y * frame.shape[0])]
                                for p in results.multi_face_landmarks[0].landmark])

        ratio = blink_ratio(mesh_coords, RIGHT_EYE, LEFT_EYE)

        # Blink detection
        if ratio > CLOSED_EYE_RATIO and not EYE_CLOSED:
            EYE_CLOSED = True
        elif ratio <= CLOSED_EYE_RATIO and EYE_CLOSED:
            TOTAL_BLINKS += 1
            EYE_CLOSED = False  

        # Ogen markeren
        cv.polylines(frame, [np.array([mesh_coords[p] for p in LEFT_EYE], dtype=np.int32)], True, (0,255,0), 1)
        cv.polylines(frame, [np.array([mesh_coords[p] for p in RIGHT_EYE], dtype=np.int32)], True, (0,255,0), 1)

        cv.putText(frame, f'Ratio: {ratio:.2f}', (30, 50), FONTS, 0.7, (0, 255, 0), 2)

    # FPS and blinks/min
    elapsed_time = time.time() - start_time
    blinks_per_minute = TOTAL_BLINKS / elapsed_time * 60
    
    if 0 < blinks_per_minute < 15:
        text = "BLINK!!!"
        (text_width, text_height), _ = cv.getTextSize(text, FONTS, 1.5, 3)
        text_x = int((frame.shape[1] - text_width) / 2)
        text_y = int((frame.shape[0] + text_height) / 2)
        cv.putText(frame, text, (text_x, text_y), FONTS, 1.5, (0, 0, 255), 3, cv.LINE_AA)



    cv.putText(frame, f'Total Blinks: {TOTAL_BLINKS}', (30, 110), FONTS, 0.7, (0, 255, 255), 2)
    cv.putText(frame, f'Blinks/Min: {int(blinks_per_minute)}', (30, 140), FONTS, 0.7, (0, 200, 255), 2)

    cv.imshow("Blink Detection", frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break


# Break
camera.release()
cv.destroyAllWindows()
