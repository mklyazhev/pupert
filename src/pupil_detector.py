import os
import multiprocessing
import itertools
import dlib
import utils
from tempfile import TemporaryDirectory


class PupilsDetector:
    def __init__(
        self,
        model_save_path=None,
        tree_depth=4,
        nu=0.1,
        cascade_depth=15,
        feature_pool_size=400,
        feature_pool_region_padding=0.0,
        landmark_relative_padding_mode=False,
        num_test_splits=50,
        oversampling_amount=5,
        oversampling_translation_jitter=0.1,
        random_seed="42",
        verbose=False
    ):
        self.model = None
        self.model_path = str(
            model_save_path or (
                utils.ROOT / 'artifacts' / 'pupils_detector_v2.dat'
            )
        )
        self.cpu_count = multiprocessing.cpu_count()
        self.tree_depth = tree_depth
        self.nu = nu
        self.cascade_depth = cascade_depth
        self.feature_pool_size = feature_pool_size
        self.feature_pool_region_padding = feature_pool_region_padding
        self.landmark_relative_padding_mode = landmark_relative_padding_mode
        self.random_seed = random_seed
        self.num_test_splits = num_test_splits
        self.oversampling_amount = oversampling_amount
        self.oversampling_translation_jitter = oversampling_translation_jitter
        self.verbose = verbose

    def fit(self, train_xml_path, cpu_usage=None):
        if self.verbose:
            print('[INFO] Setting shape predictor options...')
        options = dlib.shape_predictor_training_options()
        options.tree_depth = self.tree_depth
        options.nu = self.nu
        options.cascade_depth = self.cascade_depth
        options.feature_pool_size = self.feature_pool_size
        options.feature_pool_region_padding = self.feature_pool_region_padding
        options.landmark_relative_padding_mode = self.landmark_relative_padding_mode
        options.random_seed = self.random_seed
        options.num_test_splits = self.num_test_splits
        options.oversampling_amount = self.oversampling_amount
        options.oversampling_translation_jitter = self.oversampling_translation_jitter
        options.be_verbose = self.verbose
        options.num_threads = cpu_usage if cpu_usage else self.cpu_count
        if self.verbose:
            print('[INFO] Pupils detector options:')
            print(options)
            print('[INFO] Training shape predictor...')
        dlib.train_shape_predictor(str(train_xml_path), self.model_path, options)
        self.model = dlib.shape_predictor(self.model_path)

    def predict(self, gray_img, rect):
        shape = self.model(gray_img, rect)
        shape = utils.shape_to_np(shape)
        px, py = shape[0][0], shape[0][1]
        return (px, py)

    def eval(self, test_xml_path):
        if self.verbose:
            print('[INFO] Evaluating shape predictor...')
        error = dlib.test_shape_predictor(
            str(test_xml_path),
            self.model_path
        )
        if self.verbose:
            print(f'[INFO] Error: {error}')
        return error

    def grid_search(
        self,
        train_xml_path,
        val_xml_path,
        params_dict,
        get_best=False
    ):
        keys = list(params_dict.keys())

        combinations = list(
            itertools.product(*params_dict.values())
        )

        res = {}

        for n, values in enumerate(combinations, start=1):
            params = dict(zip(keys, values))

            model_params = {
                'tree_depth': self.tree_depth,
                'nu': self.nu,
                'cascade_depth': self.cascade_depth,
                'feature_pool_size': self.feature_pool_size,
                'feature_pool_region_padding': self.feature_pool_region_padding,
                'landmark_relative_padding_mode': self.landmark_relative_padding_mode,
                'num_test_splits': self.num_test_splits,
                'oversampling_amount': self.oversampling_amount,
                'oversampling_translation_jitter': self.oversampling_translation_jitter,
                'random_seed': self.random_seed
            }

            model_params.update(params)

            with TemporaryDirectory() as tmp_dir:
                model_save_path = os.path.join(
                    tmp_dir,
                    'tmp_model.dat'
                )

                model = PupilsDetector(
                    model_save_path=model_save_path,
                    **model_params
                )

                model.fit(train_xml_path)

                err = model.eval(val_xml_path)

            params_str = ', '.join(
                f'{key}={value}'
                for key, value in params.items()
            )

            res[params_str] = err

            if self.verbose:
                print(
                    f'[INFO] Model {n}/{len(combinations)}: '
                    f'error={err:.4f} px'
                )

        if get_best:
            return self.__get_best_params(res)

        return res

    def __get_best_params(self, grid_search_res):
        best = min(grid_search_res, key=grid_search_res.get)
        best_params = {best: grid_search_res[best]}
        return best_params

    def load(self, model_load_path):
        self.model = dlib.shape_predictor(str(model_load_path))
        self.model_path = str(model_load_path)


if __name__ == '__main__':
    pupils_detector = PupilsDetector(
        model_save_path=str(
            utils.ROOT / 'artifacts' / 'pupils_detector_v2.dat'
        ),
        tree_depth=3,
        nu=0.1,
        cascade_depth=2,
        feature_pool_size=100,
        num_test_splits=50,
        oversampling_amount=5,
        oversampling_translation_jitter=0.1,
        verbose=True
    )

    data = utils.ROOT / 'data' / 'pupils'

    pupils_detector.fit(
        data / 'ibug_300W_pupils_train.xml'
    )

    val_error = pupils_detector.eval(
        data / 'ibug_300W_pupils_val.xml'
    )

    test_error = pupils_detector.eval(
        data / 'ibug_300W_pupils_test.xml'
    )

    print(f'Validation error: {val_error:.4f} px')
    print(f'Test error: {test_error:.4f} px')
