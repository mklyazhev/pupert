import cv2
import dlib
import utils


class EyesDetector:
    def __init__(self):
        self.__face_detector = dlib.get_frontal_face_detector()
        self.__landmarks_detector = dlib.shape_predictor(
            str(utils.ROOT / 'artifacts' / 'eye_detector.dat')
        )

    def detect_landmarks(self, image, return_rect=False):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) \
            if image.ndim == 3 else image

        rects = self.__face_detector(rgb, 1)

        if not rects:
            return (None, None) if return_rect else None

        rect = max(
            rects,
            key=lambda r: r.width() * r.height()
        )

        landmarks = self.__landmarks_detector(rgb, rect)
        landmarks = utils.shape_to_np(landmarks)

        return (landmarks, rect) if return_rect else landmarks

    def predict(self, image, landmarks=None):
        if landmarks is None:
            landmarks = self.detect_landmarks(image)

        if landmarks is None:
            return None

        h, w = image.shape[:2]
        eyes = []

        for first, last in [(0, 3), (6, 9)]:
            x1, y1, x2, y2 = self.__get_single_eye_rect(
                landmarks[first],
                landmarks[last]
            )

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            if x2 <= x1 or y2 <= y1:
                return None

            eyes.append((x1, y1, x2, y2))

        return eyes

    def __get_single_eye_rect(
        self,
        left_edge_coord,
        right_edge_coord,
        add=10
    ):
        dx = right_edge_coord[0] - left_edge_coord[0]
        width = int(abs(dx) + add * 2)

        cx = (left_edge_coord[0] + right_edge_coord[0]) / 2
        cy = (left_edge_coord[1] + right_edge_coord[1]) / 2

        sx = int(cx - width / 2)
        sy = int(cy - width / 2)

        return sx, sy, sx + width, sy + width
