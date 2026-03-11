from __future__ import print_function

import cv2
import numpy as np

import aslam_cv as acv


def _get_aruco_module():
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "OpenCV aruco module is not available. Install OpenCV with contrib modules."
        )
    return cv2.aruco


def _resolve_charuco_dictionary_id(dictionary_name):
    aruco = _get_aruco_module()

    if isinstance(dictionary_name, int):
        return dictionary_name

    name = "DICT_5X5_1000" if dictionary_name is None else str(dictionary_name)
    name = name.upper().replace("*", "X").replace(" ", "")
    if not name.startswith("DICT_"):
        if name.startswith("ARUCO_"):
            name = name[len("ARUCO_"):]
        if not name.startswith("DICT_"):
            name = "DICT_" + name

    aliases = {
        "DICT_4X4": "DICT_4X4_1000",
        "DICT_5X5": "DICT_5X5_1000",
        "DICT_6X6": "DICT_6X6_1000",
        "DICT_7X7": "DICT_7X7_1000",
        "DICT_ARUCO_ORIGINAL": "DICT_ARUCO_ORIGINAL",
    }
    name = aliases.get(name, name)

    if not hasattr(aruco, name):
        available = sorted([key for key in dir(aruco) if key.startswith("DICT_")])
        raise RuntimeError(
            "Unknown Charuco dictionary '{0}'. Available dictionaries: {1}".format(
                dictionary_name, available
            )
        )
    return getattr(aruco, name)


def _create_charuco_board(aruco, squares_x, squares_y, square_length, marker_length, dictionary):
    if hasattr(aruco, "CharucoBoard") and callable(getattr(aruco, "CharucoBoard")):
        # OpenCV >= 4.7 style
        return aruco.CharucoBoard((squares_x, squares_y), square_length, marker_length, dictionary)
    if hasattr(aruco, "CharucoBoard_create"):
        # OpenCV 3/4 legacy style
        return aruco.CharucoBoard_create(
            squares_x, squares_y, square_length, marker_length, dictionary
        )
    raise RuntimeError("Your OpenCV aruco module does not provide CharucoBoard support.")


def _create_detector_parameters(aruco):
    if hasattr(aruco, "DetectorParameters"):
        return aruco.DetectorParameters()
    if hasattr(aruco, "DetectorParameters_create"):
        return aruco.DetectorParameters_create()
    raise RuntimeError("Your OpenCV aruco module does not provide DetectorParameters.")


class CharucoGridDetector(object):
    """
    Charuco detector adapter that mimics aslam_cv.GridDetector's API:
      - target()
      - findTarget(...)
      - findTargetNoTransformation(...)
    """

    supports_multithreading = False

    def __init__(
        self,
        camera_geometry,
        target_params,
        showCorners=False,
        showReproj=False,
        showOneStep=False,
    ):
        del showReproj  # Not used in Charuco extraction path.

        self.camera_geometry = camera_geometry
        self.show_corners = showCorners
        self.show_one_step = showOneStep

        self.squares_x = int(target_params["squaresX"])
        self.squares_y = int(target_params["squaresY"])
        self.square_length = float(target_params["squareLength"])
        self.marker_length = float(target_params["markerLength"])
        self.min_corners = int(
            target_params.get(
                "minCorners", max(4, max(self.squares_x - 1, self.squares_y - 1) + 1)
            )
        )

        if self.squares_x < 2 or self.squares_y < 2:
            raise RuntimeError("Charuco board requires squaresX >= 2 and squaresY >= 2.")
        if self.marker_length >= self.square_length:
            raise RuntimeError("Charuco markerLength must be smaller than squareLength.")

        self.aruco = _get_aruco_module()
        dictionary_id = _resolve_charuco_dictionary_id(target_params.get("dictionary", None))

        if hasattr(self.aruco, "getPredefinedDictionary"):
            self.dictionary = self.aruco.getPredefinedDictionary(dictionary_id)
        else:
            self.dictionary = self.aruco.Dictionary_get(dictionary_id)

        self.board = _create_charuco_board(
            self.aruco,
            self.squares_x,
            self.squares_y,
            self.square_length,
            self.marker_length,
            self.dictionary,
        )
        self.detector_params = _create_detector_parameters(self.aruco)

        if hasattr(self.aruco, "CORNER_REFINE_SUBPIX"):
            try:
                self.detector_params.cornerRefinementMethod = self.aruco.CORNER_REFINE_SUBPIX
            except Exception:
                pass

        self.aruco_detector = None
        if hasattr(self.aruco, "ArucoDetector"):
            self.aruco_detector = self.aruco.ArucoDetector(self.dictionary, self.detector_params)

        # Reuse checkerboard target type so all downstream geometry/calibration code works.
        rows = self.squares_y - 1
        cols = self.squares_x - 1
        checker_opts = acv.CheckerboardOptions()
        checker_opts.showExtractionVideo = False
        checker_opts.performFastCheck = False
        checker_opts.filterQuads = False
        checker_opts.useAdaptiveThreshold = True
        checker_opts.normalizeImage = True
        checker_opts.windowWidth = 5
        self.grid = acv.GridCalibrationTargetCheckerboard(
            rows,
            cols,
            self.square_length,
            self.square_length,
            checker_opts,
        )

        if self.show_corners:
            cv2.namedWindow("Charuco corners", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Charuco corners", 640, 480)

    def target(self):
        return self.grid

    def _detect_markers(self, gray):
        if self.aruco_detector is not None:
            return self.aruco_detector.detectMarkers(gray)
        return self.aruco.detectMarkers(
            gray, self.dictionary, parameters=self.detector_params
        )

    def _parse_args(self, args):
        if len(args) == 2:
            stamp, image = args
        elif len(args) == 1:
            stamp = acv.Time(0, 0)
            image = args[0]
        else:
            raise RuntimeError(
                "Expected (stamp, image) or (image), got {0} arguments".format(len(args))
            )
        return stamp, image

    def _extract_observation(self, stamp, image, with_transformation):
        gray = image
        if len(gray.shape) == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        gray = np.ascontiguousarray(gray)

        observation = acv.GridCalibrationTargetObservation(self.grid)
        observation.setTime(stamp)
        observation.setImage(gray)

        corners, ids, _ = self._detect_markers(gray)
        if ids is None or len(ids) == 0:
            self._show_extraction(gray, corners, ids, None, None, False)
            return False, observation

        retval, charuco_corners, charuco_ids = self.aruco.interpolateCornersCharuco(
            corners, ids, gray, self.board
        )
        if (
            charuco_ids is None
            or charuco_corners is None
            or int(retval) <= 0
            or len(charuco_ids) < self.min_corners
        ):
            self._show_extraction(
                gray, corners, ids, charuco_corners, charuco_ids, False
            )
            return False, observation

        max_corners = self.grid.size()
        for cid, point in zip(charuco_ids.flatten(), charuco_corners.reshape(-1, 2)):
            idx = int(cid)
            if idx < 0 or idx >= max_corners:
                continue
            observation.updateImagePoint(idx, np.array([point[0], point[1]], dtype=np.float64))

        success = True
        if with_transformation:
            success, T_t_c = self.camera_geometry.estimateTransformation(observation)
            if success:
                observation.set_T_t_c(T_t_c)

        self._show_extraction(
            gray, corners, ids, charuco_corners, charuco_ids, success
        )
        return success, observation

    def _show_extraction(
        self, gray, marker_corners, marker_ids, charuco_corners, charuco_ids, success
    ):
        if not self.show_corners:
            return

        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if marker_ids is not None and len(marker_ids) > 0:
            self.aruco.drawDetectedMarkers(image, marker_corners, marker_ids)
        if charuco_ids is not None and charuco_corners is not None and len(charuco_ids) > 0:
            self.aruco.drawDetectedCornersCharuco(image, charuco_corners, charuco_ids)
        if not success:
            cv2.putText(
                image,
                "Detection failed! (frame not used)",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.imshow("Charuco corners", image)
        cv2.waitKey(0 if self.show_one_step else 1)

    def findTarget(self, *args):
        stamp, image = self._parse_args(args)
        return self._extract_observation(stamp, np.array(image), with_transformation=True)

    def findTargetNoTransformation(self, *args):
        stamp, image = self._parse_args(args)
        return self._extract_observation(
            stamp, np.array(image), with_transformation=False
        )
