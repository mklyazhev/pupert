import time
import dlib
import cv2

from eye_detector import EyesDetector
from pupil_detector import PupilsDetector
from sota import PupilsDetectorSOTA

import utils


class Cam:
    def __init__(self):
        self.eye_detector = EyesDetector()

        self.pupil_detector = PupilsDetector()

        self.pupil_detector.load(
            str(utils.ROOT / 'artifacts' / 'pupils_detector_v2.dat')
        )

        self.sota = PupilsDetectorSOTA(
            eyes_detector=self.eye_detector
        )

    def run(self, model='ert', show_eye_rect=False, show_fps=False):
        cap = cv2.VideoCapture(0)

        try:
            if not cap.isOpened():
                raise RuntimeError('Could not open camera')

            frame_count = 0
            start_time = time.perf_counter()

            while True:
                ret, image = cap.read()

                if not ret or image is None:
                    break

                if model == 'ert':
                    self.__detect_ert(image, show_eye_rect)
                else:
                    self.__detect_sota(image)

                if show_fps:
                    frame_count += 1

                    elapsed = time.perf_counter() - start_time

                    fps = self.__calc_fps(frame_count, elapsed)

                    utils.draw_text(image, str(fps))

                cv2.imshow('Cam', image)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()

    def __detect_sota(self, image):
        pupils = self.sota.predict(image)

        if pupils:
            for pupil in pupils:
                utils.draw_circle(image, pupil)

    def __detect_ert(self, image, show_eye_rect=False):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        eyes = self.eye_detector.predict(image)

        if not eyes:
            return

        for x1, y1, x2, y2 in eyes:
            if show_eye_rect:
                utils.draw_rect(
                    image,
                    (x1, y1),
                    (x2 - 1, y2 - 1),
                    color=(0, 255, 0)
                )

            rect = dlib.rectangle(
                x1, y1, x2 - 1, y2 - 1
            )

            x, y = self.pupil_detector.predict(gray, rect)

            utils.draw_circle(image, (x, y))

    def __calc_fps(self, frame_count, elapsed_time):
        return int(frame_count / elapsed_time) \
            if elapsed_time > 0 else 0


if __name__ == '__main__':
    cam = Cam()

    cam.run(
        model='ert',
        show_eye_rect=False,
        show_fps=True
    )
