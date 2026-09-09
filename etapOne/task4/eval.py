# -*- coding: utf-8 -*-
import cv2
import numpy as np


_LANE_DISTANCES = (34.36, 22.82, 16.82)  # дальняя, средняя, ближняя


def load_tools():
    """
         Функция осуществляет загрузку данных из файлов.
         Вы можете приложить к решению можете приложить к решению изображения с шаблонами или
         модели машинного обучения.

         Выходные данные: список с данными, извлечёнными из файлов.

         Примеры выходных данных: [template_img_1, template_img_2]
                                  [model_1, model_2]
                                  [img1, img2, img3, model_1, model_2]
                                  []

         Если вы не собираетесь использовать эту функцию, пусть возвращает пустой список [].

         Список, который вернёт эта функция, будет передан вторым аргументом в predict_violations.
    """

    return []


def _lane_number(center_y: float, frame_height: int) -> int:
    """Номер полосы от дальней (0) к ближней (2)."""
    relative_y = center_y / float(frame_height)
    if relative_y < 0.42:
        return 0
    if relative_y < 0.57:
        return 1
    return 2


def _split_tracks(detections: list, max_gap: int = 3) -> list:
    """Разделяет последовательные появления машин на одной полосе."""
    tracks = []
    for detection in detections:
        if not tracks or detection[0] - tracks[-1][-1][0] > max_gap:
            tracks.append([detection])
        else:
            tracks[-1].append(detection)
    return tracks


def _track_speed(track: list, lane: int, frame_width: int, fps: float) -> float:
    """Оценивает скорость по наклону траектории центра автомобиля."""
    maximum_width = max(item[3] for item in track)

    # У краёв кадра автомобиль виден лишь частично, из-за чего центр рамки
    # смещён. Для регрессии используем только полностью видимые положения.
    points = [
        item for item in track
        if item[1] > 2
        and item[1] + item[3] < frame_width - 2
        and item[3] > 0.85 * maximum_width
    ]
    if len(points) < 3:
        return 0.0

    frames = np.asarray([item[0] for item in points], dtype=np.float64)
    centers = np.asarray(
        [item[1] + item[3] / 2.0 for item in points], dtype=np.float64
    )
    pixels_per_frame = float(np.polyfit(frames, centers, 1)[0])
    meters_per_second = (
        pixels_per_frame / frame_width * _LANE_DISTANCES[lane] * fps
    )
    return meters_per_second * 3.6



def predict_violations(video: cv2.VideoCapture, tools_list: list) -> list:
    """
         Функция определяющая скорости автомобилей на видео.
         Входные данные: объект, возвращаемый cv2.VideoCapture
         Выходные данные: список скоростей автомобилей.
                          Скорости должны быть в порядке полного исчезновения
                          соответствующих машин из кадра.

         Примеры вывода: [18, 30] - два автомобиля покинули кадр.
                         [] - автомобили не покидали кадр.
    """

    fps = float(video.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ret, background = video.read()
    if not ret or background is None:
        return []
    if frame_width <= 0 or frame_height <= 0:
        frame_height, frame_width = background.shape[:2]

    background_gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), dtype=np.uint8)
    detections_by_lane = [[], [], []]
    frame_number = 0

    while True:
        ret, image = video.read()
        if not ret:
            break
        frame_number += 1

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        difference = cv2.absdiff(background_gray, gray)
        foreground = cv2.threshold(
            difference, 25, 255, cv2.THRESH_BINARY
        )[1]
        foreground = cv2.morphologyEx(
            foreground, cv2.MORPH_OPEN, kernel
        )
        contours, _ = cv2.findContours(
            foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        candidates = [[], [], []]
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if (
                y > 0.27 * frame_height
                and area > 250
                and width > 15
                and height > 10
            ):
                lane = _lane_number(y + height / 2.0, frame_height)
                candidates[lane].append((area, x, y, width, height))

        for lane in range(3):
            if candidates[lane]:
                area, x, y, width, height = max(candidates[lane])
                detections_by_lane[lane].append(
                    (frame_number, x, y, width, height, area)
                )

    results = []
    for lane, detections in enumerate(detections_by_lane):
        for track in _split_tracks(detections):
            # Полностью вышедшая машина в последнем видимом кадре касается
            # правого края; короткие шумовые дорожки также отбрасываются.
            last = track[-1]
            reached_right_edge = last[1] + last[3] >= frame_width - 2
            if len(track) < 5 or not reached_right_edge:
                continue

            speed = _track_speed(track, lane, frame_width, fps)
            if speed > 0:
                results.append((last[0], int(round(speed))))

    results.sort(key=lambda item: item[0])
    return [speed for _, speed in results]
