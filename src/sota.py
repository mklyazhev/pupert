import numpy as np
import cv2
import utils

from eye_detector import EyesDetector


class PupilsDetectorSOTA:
    def __init__(self, threshold=60, eyes_detector=None):
        self.eyes_detector = eyes_detector or EyesDetector()
        self.__threshold = threshold

    def predict(self, image, landmarks=None, eye_rects=None):
        if landmarks is None:
            landmarks = self.eyes_detector.detect_landmarks(image)

        if landmarks is None:
            return None

        if eye_rects is None:
            eye_rects = self.eyes_detector.predict(image, landmarks)

        if eye_rects is None:
            return None

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) \
            if image.ndim == 3 else image

        result = []

        for indices, eye in zip(
            (utils.LEFT_EYE_POINTS, utils.RIGHT_EYE_POINTS),
            eye_rects
        ):
            x1, y1, x2, y2 = eye

            roi = gray[y1:y2, x1:x2]

            if roi.size == 0:
                return None

            points = (
                landmarks[indices].astype(np.int32)
                - np.array([x1, y1], dtype=np.int32)
            )

            mask = np.zeros(roi.shape, dtype=np.uint8)

            cv2.fillConvexPoly(mask, points, 255)

            k = max(3, int(0.07 * (x2 - x1)) | 1)
            kernel = np.ones((k, k), np.uint8)

            mask = cv2.dilate(mask, kernel, iterations=1)

            _, binary = cv2.threshold(
                roi,
                self.__threshold,
                255,
                cv2.THRESH_BINARY_INV
            )

            binary[mask == 0] = 0

            binary = cv2.morphologyEx(
                binary,
                cv2.MORPH_CLOSE,
                np.ones((3, 3), np.uint8)
            )

            binary[mask == 0] = 0

            point = self.__contouring(binary)

            if point is None:
                return None

            result.append((
                point[0] + x1,
                point[1] + y1
            ))

        return result

    def __contouring(self, binary):
        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        contour = max(contours, key=cv2.contourArea)

        moments = cv2.moments(contour)

        if moments['m00'] <= 0:
            return None

        return (
            int(round(moments['m10'] / moments['m00'])),
            int(round(moments['m01'] / moments['m00']))
        )
