# -*- coding: utf-8 -*-
import numpy as np
import cv2
import base64
import zlib


_SERVICES = ("car wash", "gas station", "tire service", "auto repair shop")

# Усреднённые нормализованные маски четырёх пиктограмм (4 x 40 x 40,
# uint8), сжатые, чтобы решение не зависело от внешних файлов.
_TEMPLATES_B85 = (
    "c-rllJC55h5QgUrKE}2#7VNg=0bIFPv49HRz$ai~z=e8OIsn^rgA^)rjXeW1LsAkclN1wdHbLOQ!m{O0^Zdz`4DipGv{trorjfHPoRnAMuCh)Z>}oac5^?7W*WXwBjMm+$dDIvQcL~>8T##qS^%tlVBDpV~GjJ~#Vth2iEc8W(@&jBn&vA}LcdusU-1}^`66C@ipi~JnvJc$l;*a^Tsl8?^mc3-@Ek=Pac|}oV)A#Pr7;`OD%vHqa$zgxaR&hu&G-v3qSxzP#&*O1+?8~I<!a}Bn<SrKTEa?Ze8Y3Stdwr;wB#`B{YUSo-xpaZbA_qyu@;el`w1r+ynR-bKu`uqYytL%TopTsn>l6b?#U{_4=S8?|j52T^2`Axc+Z{i)sSPV`>A%1Yk!87QnwUFAmg73|1Zn04&c)s3hN+F~rqA`)%Gp+~YvDS7YHw~1>!v-<d!v^+*G<-CGt@bntk1fuask`pW^9M+rU4qb6{~Vf&>b#Lw89-NG;#JXaYG|_bmD~dqEcUmwSOI7Q=A8Z&SmE?I1U?&qD>uH<hWoDS3d2FOjtm>!>CcQ8U$J~ZZ0On`2P`tvQ`rt`&3pFt5Jnd9<)rUaFT7DJu$w>&qY>*>NR7)_0~`XP7{ap0T(YP`qF<;f-d2BW1OK_xe!}u=gtQ|(Thf_5-!xG*-0o``${Osh=VyUhW>EikvD6cIi=%UTnzP5eD*E4mQe2kYIMz5wh6&ASvcVL?x0<hQ%*%A5enG^JaU?5h3PE@!iE!d4t|FdMQ(&`9XT#O<@=IIaN+2@#Z%Hh6>*Bp_fV;m8tE-5g{2eCEjDT*rL9Of>>qh<I_3QAkZR<ySoC@!U5QBfv#x}8LeZ=g-xksziiA5kcfbguUBcRBK<gUP@%jkv5OK4%wH{q2V_0w6IaaAV7L5?=qPNQVB9Ef7ZCLWm6<}y<VGE*fUF$i7cy7sm!rpH!KM=h~m~Epf+_$Eu6M&mHX85>U%Fd5ml%F@^_|W<|R^;A7a^7nBy^sa!<)!6m@YXQ8M(%z0*FSGR9QW4vuzGuPPwv0qT6GVN*w@%kXsEaK"
)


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

         Список, который вернёт эта функция, будет передан третьим аргументом в predict_turn_number.
    """

    raw = zlib.decompress(base64.b85decode(_TEMPLATES_B85.encode("ascii")))
    templates = np.frombuffer(raw, dtype=np.uint8).reshape(4, 40, 40)
    return [templates]


def _find_signs(image: np.ndarray) -> list:
    """Возвращает рамки знаков в порядке поворотов: снизу вверх."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (90, 100, 40), (135, 255, 255))
    contours, _ = cv2.findContours(
        blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    min_area = image.size / 2000.0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        fill = area / float(w * h)
        if (
            y > image.shape[0] * 0.22
            and 0.55 < h / float(w) < 1.7
            and area > min_area
            and fill > 0.88
        ):
            boxes.append((x, y, w, h))

    boxes.sort(key=lambda box: box[1] + box[3] / 2.0, reverse=True)
    return boxes


def _extract_logo(image: np.ndarray, box: tuple) -> np.ndarray:
    """Выделяет пиктограмму и приводит её к бинарной маске 40 x 40."""
    x, y, w, h = box
    sign = image[y:y + h, x:x + w]
    hsv = cv2.cvtColor(sign, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 180), (180, 90, 255))

    count, _, stats, _ = cv2.connectedComponentsWithStats(white)
    components = [
        i for i in range(1, count)
        if stats[i, cv2.CC_STAT_AREA] > 0.15 * w * h
    ]
    if not components:
        raise ValueError("white logo area was not found")

    component = max(components, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    xx, yy, ww, hh = stats[component, :4]
    padding = max(1, round(min(ww, hh) * 0.05))
    inner = sign[
        yy + padding:yy + hh - padding,
        xx + padding:xx + ww - padding,
    ]
    dark = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) < 100
    rows, columns = np.nonzero(dark)
    if columns.size == 0:
        raise ValueError("logo pixels were not found")

    logo = dark[
        rows.min():rows.max() + 1,
        columns.min():columns.max() + 1,
    ].astype(np.uint8)
    scale = min(34.0 / logo.shape[1], 34.0 / logo.shape[0])
    new_size = (
        max(1, round(logo.shape[1] * scale)),
        max(1, round(logo.shape[0] * scale)),
    )
    logo = cv2.resize(logo, new_size, interpolation=cv2.INTER_NEAREST)

    result = np.zeros((40, 40), dtype=np.uint8)
    offset_y = (40 - logo.shape[0]) // 2
    offset_x = (40 - logo.shape[1]) // 2
    result[
        offset_y:offset_y + logo.shape[0],
        offset_x:offset_x + logo.shape[1],
    ] = logo
    return result


def predict_turn_number(image: np.ndarray, service: str, tools_list: list) -> int:
    """
         Функция, определяющая номер поворота к сервису, конкретного типа.
         Входные данные: изображение (bgr), строка с типом сервиса.
                         Возможны четыре варианта строк с типом сервисов:
                         "car wash", "gas station", "tire service", "auto repair shop".

         Выходные данные: номер поворота (int).
                          Возможные варианты: 1, 2, 3, 4.

         Пример вывода: 1
                        3
    """

    if image is None or image.size == 0:
        raise ValueError("image must be a non-empty BGR image")
    if service not in _SERVICES:
        raise ValueError("unknown service: " + str(service))

    boxes = _find_signs(image)
    if len(boxes) != 4:
        raise ValueError("expected 4 service signs, found " + str(len(boxes)))

    templates = tools_list[0] if tools_list else load_tools()[0]
    template = templates[_SERVICES.index(service)].astype(np.float32)
    distances = []
    for box in boxes:
        logo = _extract_logo(image, box).astype(np.float32) * 255.0
        distances.append(np.mean((logo - template) ** 2))

    return int(np.argmin(distances)) + 1
