import argparse
import time
import dlib
import cv2

from eye_detector import EyesDetector
from pupil_detector import PupilsDetector
from sota import PupilsDetectorSOTA

import utils


SHOW_ITEMS = {'face', 'landmarks', 'eyes', 'pupils', 'fps'}

KEY_BINDINGS = {
    ord('1'): 'face',
    ord('2'): 'landmarks',
    ord('3'): 'eyes',
    ord('4'): 'pupils',
    ord('5'): 'fps'
}

class Cam:
    def __init__(self):
        self.eye_detector = EyesDetector()

        self.pupil_detector = PupilsDetector()

        self.pupil_detector.load(
            str(utils.ROOT / 'artifacts' / 'pupils_detector.dat')
        )

        self.sota = PupilsDetectorSOTA(
            eyes_detector=self.eye_detector
        )

    def run(self, model='ert', show=None):
        if show is None:
            show = {'pupils', 'fps'}
        else:
            show = set(show)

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

                self.__detect(image, model, show)

                frame_count += 1
                elapsed = time.perf_counter() - start_time

                if 'fps' in show:
                    fps = self.__calc_fps(
                        frame_count,
                        elapsed
                    )
                    utils.draw_text(image, f'FPS: {fps}')

                cv2.imshow('Pupert', image)

                key = cv2.waitKey(1) & 0xFF

                if key in (ord('q'), ord('Q'), 27):
                    break

                if key in KEY_BINDINGS:
                    item = KEY_BINDINGS[key]

                    if item in show:
                        show.remove(item)
                    else:
                        show.add(item)

                elif key == ord('0'):
                    show = set() if show == SHOW_ITEMS \
                        else SHOW_ITEMS.copy()

        finally:
            cap.release()
            cv2.destroyAllWindows()

    def __detect(self, image, model, show):
        landmarks, face = self.eye_detector.detect_landmarks(
            image,
            return_rect=True
        )

        if landmarks is None:
            return

        eyes = self.eye_detector.predict(image, landmarks)
        pupils = []

        if eyes:
            if model == 'ert':
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                for x1, y1, x2, y2 in eyes:
                    rect = dlib.rectangle(
                        x1, y1, x2 - 1, y2 - 1
                    )

                    pupil = self.pupil_detector.predict(
                        rgb, rect
                    )

                    pupils.append(pupil)

            elif model == 'sota':
                pupils = self.sota.predict(
                    image,
                    landmarks,
                    eyes
                ) or []

        if 'face' in show:
            utils.draw_rect(
                image,
                (face.left(), face.top()),
                (face.right(), face.bottom()),
                color=(255, 0, 0)
            )

        if 'eyes' in show and eyes:
            for x1, y1, x2, y2 in eyes:
                utils.draw_rect(
                    image,
                    (x1, y1),
                    (x2 - 1, y2 - 1),
                    color=(0, 255, 0)
                )

        if 'landmarks' in show:
            for x, y in landmarks:
                utils.draw_circle(
                    image,
                    (int(x), int(y)),
                    radius=2,
                    color=(0, 255, 255),
                    thickness=-1
                )

        if 'pupils' in show:
            for x, y in pupils:
                utils.draw_circle(
                    image,
                    (int(x), int(y)),
                    radius=3,
                    color=(0, 0, 255),
                    thickness=2
                )

    def __calc_fps(self, frame_count, elapsed_time):
        return int(frame_count / elapsed_time) \
            if elapsed_time > 0 else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Pupert real-time pupil detection'
    )

    parser.add_argument(
        '--model',
        choices=['ert', 'sota'],
        default='ert'
    )

    parser.add_argument(
        '--show',
        nargs='+',
        choices=[
            'face',
            'landmarks',
            'eyes',
            'pupils',
            'fps',
            'all',
            'none'
        ],
        default=['pupils', 'fps']
    )

    args = parser.parse_args()
    show = set(args.show)

    if show == {'all'}:
        show = SHOW_ITEMS.copy()
    elif show == {'none'}:
        show = set()
    elif 'all' in show or 'none' in show:
        parser.error(
            'all and none must be used separately'
        )

    cam = Cam()
    cam.run(
        model=args.model,
        show=show
    )
