# -*- coding: utf-8 -*-
import numpy as np
import cv2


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

         Список, который вернёт эта функция, будет передан вторым аргументом в predict_sticker.
    """

    return []


def _sticker_candidates(image: np.ndarray) -> list:
    """Находит компактные зелёные и оранжевые прямоугольники."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (32, 90, 35), (95, 255, 255))
    orange = cv2.inRange(hsv, (3, 100, 100), (32, 255, 255))
    mask = cv2.bitwise_or(green, orange)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width == 0 or height == 0:
            continue
        area = cv2.contourArea(contour)
        aspect = width / float(height)
        rectangularity = area / float(width * height)
        if (
            1.15 < aspect < 2.5
            and rectangularity > 0.65
            and 20 < width < 160
            and 15 < height < 110
        ):
            candidates.append((x, y, width, height))
    return candidates


def _classify_sticker(sticker_hsv: np.ndarray) -> str:
    """Различает цвет электричества и формы значков D/бензоколонки."""
    if sticker_hsv.shape[0] > 4 and sticker_hsv.shape[1] > 4:
        inner = sticker_hsv[2:-2, 2:-2]
    else:
        inner = sticker_hsv

    # Оранжевый фон однозначно соответствует электричеству.
    if float(np.median(inner[:, :, 0])) < 35.0:
        return "Energy"

    # На зелёном фоне символ имеет намного большую яркость. У буквы D
    # ограничивающий прямоугольник уже, чем у пиктограммы бензоколонки.
    bright = cv2.inRange(inner, (25, 100, 180), (90, 255, 255))
    contours, _ = cv2.findContours(
        bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("fuel icon was not found")
    _, _, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    icon_aspect = width / float(height)
    return "Petrol" if icon_aspect >= 0.915 else "Diesel"



def predict_sticker(image: np.ndarray, tools_list: list) -> tuple:
    """
         Функция детектирования и распознавания на изображении маркировки типа топлива.
         Входные данные: изображение (bgr), прочитанное cv2.imread.
         Выходные данные: (x1, y1, x2, y2), "Type"

                          (x1, y1, x2, y2) - координаты левого верхнего и правого нижнего угла
                                             ограничивающего маркировку прямоугольника.

                          "Type" - строка с типом топлива, изображённым на маркировке.
                                   Возможны три варианта: "Petrol", "Diesel", "Energy".

         Пример вывода: (611, 679, 696, 735), "Energy"
    """
    if image is None or image.size == 0:
        raise ValueError("image must be a non-empty BGR image")

    candidates = _sticker_candidates(image)
    if not candidates:
        raise ValueError("fuel sticker was not found")

    # Другие цветные прямоугольники принадлежат оформлению АЗС и находятся
    # выше. Маркировка всегда размещена на кузове автомобиля, поэтому среди
    # геометрически подходящих кандидатов выбираем самый нижний.
    x, y, width, height = max(candidates, key=lambda box: box[1])
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sticker_hsv = hsv[y:y + height, x:x + width]
    sticker_type = _classify_sticker(sticker_hsv)

    return (x, y, x + width, y + height), sticker_type
