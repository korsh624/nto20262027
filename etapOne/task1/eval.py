# -*- coding: utf-8 -*-
import numpy as np
import cv2


def predict_road_broken(image: np.ndarray) -> str:
    """
         Функция, определяющая, прерывается ли дорога на изображении.
         Входные данные: изображение (bgr), прочитанное cv2.imread.
         Выходные данные: строка "yes" или "no".
                          "yes" - дорога прерывается
                          "no" - дорога непрерывна

         Примеры вывода: "yes"
                         "no"
    """

    if image is None or image.size == 0:
        raise ValueError("image must be a non-empty BGR image")

    # После порога Оцу JPEG-артефакты на белом фоне исчезают, а чёрная
    # дорога остаётся. Небольшой порог по числу пикселей в столбце также
    # не даёт одиночному шумовому пикселю замаскировать разрыв.
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, road_mask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    min_road_pixels = max(1, image.shape[0] // 200)
    road_in_column = np.count_nonzero(road_mask, axis=0) >= min_road_pixels

    road_columns = np.flatnonzero(road_in_column)
    if road_columns.size == 0:
        return "yes"

    # Пустые поля слева и справа не являются разрывом. Разрывом считается
    # только пустой вертикальный срез между первой и последней частями дороги.
    first, last = road_columns[0], road_columns[-1]
    is_broken = np.any(~road_in_column[first:last + 1])
    return "yes" if is_broken else "no"
