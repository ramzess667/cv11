import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

# Загружаем каскады Хаара для лиц и глаз
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# Проверяем, загрузились ли каскады
if face_cascade.empty() or eye_cascade.empty():
    print("Ошибка: Не удалось загрузить каскады Хаара")
    exit()

# Путь к шрифту Windows, поддерживающему кириллицу
font_path = "C:/Windows/Fonts/arial.ttf"  # Убедись, что этот шрифт есть
if not os.path.exists(font_path):
    print("Ошибка: Шрифт Arial не найден. Укажи путь к шрифту с поддержкой кириллицы.")
    exit()

# Открываем веб-камеру
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Ошибка: Не удалось открыть веб-камеру")
    exit()

while True:
    success, img = cap.read()
    if not success:
        print("Ошибка: Не удалось захватить кадр")
        break

    # Преобразуем кадр в оттенки серого
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Обнаруживаем лица
    faces = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=19)

    # Счетчик лиц
    face_count = len(faces)

    # Рисуем прямоугольники вокруг лиц и глаз
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        img_gray_face = img_gray[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(img_gray_face, scaleFactor=1.1, minNeighbors=19)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(img, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 0, 0), 2)

    # Преобразуем изображение OpenCV в PIL для поддержки кириллицы
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = ImageFont.truetype(font_path, 30)
    text = f"Лица: {face_count}"
    draw.text((10, 10), text, font=font, fill=(255, 0, 0, 255))

    # Преобразуем обратно в OpenCV
    img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # Показываем кадр
    cv2.imshow('Face Detection', img)

    # Выход по нажатию пробела
    if cv2.waitKey(1) & 0xFF == ord(' '):
        break

# Освобождаем ресурсы
cap.release()
cv2.destroyAllWindows()