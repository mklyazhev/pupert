import hashlib
import argparse
import os
import numpy as np
import cv2
import re
import shutil
from math import ceil
from xml_handler import XmlHandler
from eye_detector import EyesDetector
from sota import PupilsDetectorSOTA
import utils


class DatasetGenerator:
    def __init__(self, dir_from, dir_to, n_samples=None, skip_pattern='^.*_([2-9]|\d{2}).*$',
                 target_extensions=('.png', '.jpg'), delete_origin=False, verbose=False):
        self.dir_from = dir_from
        self.dir_to = dir_to
        self.skip_pattern = skip_pattern
        self.target_extensions = target_extensions
        self.delete_origin = delete_origin
        self.verbose = verbose
        self.n_samples = n_samples if n_samples else self.__scan_dir()
        self.eyes_detector = EyesDetector()
        self.pupils_detector = PupilsDetectorSOTA(
            eyes_detector=self.eyes_detector
        )
        self.xml_handler = XmlHandler()
        self.samples_xml = self.xml_handler.create_element('images')

    def __scan_dir(self):
        count = 0
        for root, dirs, files in os.walk(self.dir_from, topdown=True):
            count += len([file for file in files if file.endswith(self.target_extensions) and not self.__check_skip_pattern(file)])
        return count

    def gen_dataset(self):
        os.makedirs(self.dir_to, exist_ok=True)

        self.samples_xml = self.xml_handler.create_element('images')

        if self.verbose:
            print(f'[INFO] Count samples = {self.n_samples}')

        self.__process_dir()

        print(f'Accepted photos: {len(self.samples_xml)}')
        print(f'Accepted eyes: {2 * len(self.samples_xml)}')

        if len(self.samples_xml) == 0:
            raise RuntimeError('No valid pupil labels')

        dataset_xml = self.__create_label_xml(self.samples_xml)

        self.xml_handler.save_xml(
            dataset_xml,
            os.path.join(self.dir_to, 'ibug_300W_pupils.xml')
        )

        if self.verbose:
            print('\n[INFO] Dataset generated successfully')

    def __process_dir(self):
        count_processed_samples = 0
        for root, dirs, files in os.walk(self.dir_from, topdown=True):
            dirs.sort()
            for file in sorted(files):
                if file.endswith(self.target_extensions) and not self.__check_skip_pattern(file):
                    self.__process_img(os.path.join(root, file))
                    count_processed_samples += 1
                    if self.verbose:
                        print(
                            f'\r[INFO] Processed: {count_processed_samples}/{self.n_samples}',
                            end='',
                            flush=True
                        )
                    if count_processed_samples == self.n_samples:
                        return

    def __check_skip_pattern(self, img_name):
        if re.search(self.skip_pattern, img_name):
            return True
        else:
            return False

    def __process_img(self, img_path):
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)

        if img is None:
            return False

        landmarks = self.eyes_detector.detect_landmarks(img)

        if landmarks is None:
            return False

        eye_rects = self.eyes_detector.predict(img, landmarks)

        if eye_rects is None:
            return False

        pupil_coords = self.pupils_detector.predict(
            img,
            landmarks,
            eye_rects
        )

        if pupil_coords is None or len(pupil_coords) != 2:
            return False

        if len(eye_rects) != 2:
            return False

        if not all(
            utils.is_pupil_in_eye_box(point, eye)
            for point, eye in zip(pupil_coords, eye_rects)
        ):
            return False

        rel = os.path.relpath(img_path, self.dir_from)
        rel = rel.replace(os.sep, '/')

        digest = hashlib.sha256(
            rel.encode('utf-8')
        ).hexdigest()[:20]

        img_name = digest + os.path.splitext(img_path)[1].lower()

        self.__add_img(img_path, img_name)

        self.__append_xml(
            img,
            img_name,
            eye_rects,
            pupil_coords
        )

        return True


    def __add_img(self, img_path, img_name):
        shutil.copy2(
            img_path,
            os.path.join(self.dir_to, img_name)
        )


    def __append_xml(self, img, img_name, eye_rects, pupil_coords):
        image = self.xml_handler.create_element(
            'image',
            attrib={
                'file': img_name,
                'width': str(img.shape[1]),
                'height': str(img.shape[0])
            }
        )

        for eye, point in zip(eye_rects, pupil_coords):
            x1, y1, x2, y2 = eye
            px, py = point

            box = self.xml_handler.create_element(
                'box',
                attrib={
                    'top': str(y1),
                    'left': str(x1),
                    'width': str(x2 - x1),
                    'height': str(y2 - y1)
                }
            )

            pupil = self.xml_handler.create_element(
                'part',
                attrib={
                    'name': '00',
                    'x': str(px),
                    'y': str(py)
                }
            )

            box.append(pupil)
            image.append(box)

        self.samples_xml.append(image)

    def __get_name(self, img_path, add, extension):
        cur_name = os.path.basename(img_path)
        name, ext = os.path.splitext(cur_name)
        name += add
        new_name = f'{name}{extension}'
        return new_name

    def __delete_origin(self, file_path):
        if os.path.exists(file_path):
            os.remove(file_path)

    def __create_label_xml(self, samples_xml):
        name_text = 'iBUG pupils coords dataset - All images.'
        comment_text = \
            '''This folder contains data downloaded from:
  http://ibug.doc.ic.ac.uk/resources/facial-point-annotations/
  The dataset is actually a combination of the AFW, HELEN, iBUG, and LFPW
  face images.'''

        # prepare main xml nodes
        dataset = self.xml_handler.create_element('dataset')
        name = self.xml_handler.create_element('name', **{'text': name_text})
        comment = self.xml_handler.create_element('comment', **{'text': comment_text})
        images = self.xml_handler.create_element('images')

        # add samples_xml to images node as child
        self.xml_handler.add_childs(images, samples_xml)

        # add childs to main xml
        childs = [name, comment, images]
        self.xml_handler.add_childs(dataset, childs)

        return dataset

    def train_test_split(self, xml_path, split_fraction=None, n_test_samples=None):
        train = self.xml_handler.create_element('images')
        test = self.xml_handler.create_element('images')
        samples_xml = self.xml_handler.parse(xml_path)
        root = self.xml_handler.get_root(samples_xml)
        train_idx, test_idx = self.__get_train_test_idx(root.findall('images/'), split_fraction, n_test_samples)
        for (i, image_xml) in enumerate(root.findall('images/')):
            if i in test_idx:
                self.xml_handler.add_childs(test, [image_xml])
            else:
                self.xml_handler.add_childs(train, [image_xml])
        train_xml = self.__create_label_xml(train)
        test_xml = self.__create_label_xml(test)
        train_xml_name = self.__get_name(xml_path, '_train', '.xml')
        test_xml_name = self.__get_name(xml_path, '_test', '.xml')
        self.xml_handler.save_xml(train_xml, os.path.join(self.dir_to, train_xml_name))
        self.xml_handler.save_xml(test_xml, os.path.join(self.dir_to, test_xml_name))

    def train_val_test_split(self, xml_path):
        root = self.xml_handler.get_root(
            self.xml_handler.parse(xml_path)
        )

        images = root.findall('images/image')
        n = len(images)

        if n < 3:
            raise ValueError('Need at least 3 valid photos')

        order = np.random.default_rng(42).permutation(n)

        n_train = min(max(1, round(n * 0.70)), n - 2)
        n_val = min(max(1, round(n * 0.15)), n - n_train - 1)

        groups = {
            'train': order[:n_train],
            'val': order[n_train:n_train + n_val],
            'test': order[n_train + n_val:]
        }

        for name, ids in groups.items():
            node = self.xml_handler.create_element('images')

            for i in ids:
                node.append(images[i])

            path = os.path.join(
                self.dir_to,
                self.__get_name(xml_path, '_' + name, '.xml')
            )

            self.xml_handler.save_xml(
                self.__create_label_xml(node),
                path
            )

            print(f'{name}: {len(ids)} photos / {2 * len(ids)} eyes')

    def __get_train_test_idx(
        self,
        root_childs,
        split_fraction=0.7,
        n_test_samples=None
    ):
        n_samples = len(root_childs)

        if n_samples < 2:
            raise ValueError('Need at least 2 images')

        if n_test_samples is not None:
            if not 1 <= n_test_samples < n_samples:
                raise ValueError('Invalid test count')

            train_count = n_samples - n_test_samples

        else:
            fraction = 0.7 if split_fraction is None else split_fraction

            if not 0 < fraction < 1:
                raise ValueError('Invalid train fraction')

            train_count = min(
                n_samples - 1,
                max(1, ceil(n_samples * fraction))
            )

        idx = np.random.default_rng(42).permutation(n_samples)

        return idx[:train_count], idx[train_count:]

    def gen_short_dataset(self, xml_path, n_short_samples=None):
        short = self.xml_handler.create_element('images')
        samples_xml = self.xml_handler.parse(xml_path)
        root = self.xml_handler.get_root(samples_xml)
        short_idx = self.__get_short_idx(root.findall('images/'), n_short_samples)
        for (i, image_xml) in enumerate(root.findall('images/')):
            if i in short_idx:
                self.xml_handler.add_childs(short, [image_xml])
        short_xml = self.__create_label_xml(short)
        short_xml_name = self.__get_name(xml_path, '_short', '.xml')
        self.xml_handler.save_xml(short_xml, os.path.join(self.dir_to, short_xml_name))

    def __get_short_idx(self, root_childs, n_short_samples=None):
        n_samples = len(root_childs)
        idx_range = np.arange(0, n_samples)
        rng = np.random.default_rng()
        short_idx = rng.choice(idx_range, size=n_short_samples, replace=False)
        return short_idx


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--source',
        default=str(
            utils.ROOT / 'data' /
            'ibug_300W_large_face_landmark_dataset'
        )
    )

    parser.add_argument(
        '--output',
        default=str(utils.ROOT / 'data' / 'pupils')
    )

    parser.add_argument('--limit', type=int, default=None)

    args = parser.parse_args()

    handler = DatasetGenerator(
        args.source,
        args.output,
        n_samples=args.limit,
        verbose=True
    )

    handler.gen_dataset()

    handler.train_val_test_split(
        os.path.join(args.output, 'ibug_300W_pupils.xml')
    )
