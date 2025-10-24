import cv2
import os
import pickle
import face_recognition
from PIL import Image
import numpy as np

# Папки
faces_dir = "faces"
pickle_dir = "pickles"
dataset_dir = "dataset_from_video"
if not os.path.exists(faces_dir):
    print("Ошибка: Создайте папку faces/ и добавьте фото.")
    exit()
if not os.path.exists(pickle_dir):
    os.makedirs(pickle_dir)
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)


# Функция обучения модели
def train_model(faces_dir, pickle_dir):
    known_encodings = []
    known_names = []

    for filename in os.listdir(faces_dir):
        if filename.lower().endswith((".jpg", ".png")):
            name = os.path.splitext(filename)[0]
            pickle_path = os.path.join(pickle_dir, f"{name}_encodings.pickle")

            if os.path.exists(pickle_path):
                with open(pickle_path, "rb") as f:
                    data = pickle.load(f)
                    known_encodings.extend(data["encodings"])
                    known_names.extend([data["name"]] * len(data["encodings"]))
                continue

            try:
                img_path = os.path.join(faces_dir, filename)
                img = Image.open(img_path).convert("RGB")
                img_array = np.array(img).astype(np.uint8)
                encodings = face_recognition.face_encodings(img_array)
                if not encodings:
                    print(f"Предупреждение: Лицо не найдено в {filename}")
                    continue

                data = {"name": name, "encodings": encodings}
                with open(pickle_path, "wb") as f:
                    pickle.dump(data, f)
                known_encodings.extend(encodings)
                known_names.extend([name] * len(encodings))
                print(f"Обучено: {name}")
            except Exception as e:
                print(f"Ошибка при обработке {filename}: {e}")

    if not known_encodings:
        print("Ошибка: Нет распознанных лиц в папке faces/")
        exit()

    return known_encodings, known_names


# Обучаем модель
try:
    known_encodings, known_names = train_model(faces_dir, pickle_dir)
except Exception as e:
    print(f"Ошибка при обучении: {e}")
    exit()

# Открываем видео
cap = cv2.VideoCapture("rock_video.mp4")
if not cap.isOpened():
    print("Ошибка: Не удалось открыть rock_video.mp4. Конвертируй в VLC.")
    exit()

# Счётчик для скриншотов
screenshot_count = 0
fps = cap.get(cv2.CAP_PROP_FPS)
multiplier = fps * 3  # Скриншот каждые 3 секунды

while True:
    ret, frame = cap.read()
    if not ret:
        print("Конец видео")
        break

    # Уменьшаем кадр для скорости
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB).astype(np.uint8)

    # Находим лица
    try:
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        # Сравниваем лица
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            top, right, bottom, left = top * 2, right * 2, bottom * 2, left * 2  # Масштабируем обратно
            name = "Неизвестный"
            matches = face_recognition.compare_faces(known_encodings, face_encoding)
            if True in matches:
                first_match_index = matches.index(True)
                name = known_names[first_match_index]

            # Рисуем прямоугольник и имя
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    except Exception as e:
        pass  # Пропускаем кадры с ошибками

    # Создаём скриншот
    frame_id = int(round(cap.get(1)))
    if frame_id % multiplier == 0:
        screenshot_path = os.path.join(dataset_dir, f"{screenshot_count}.jpg")
        cv2.imwrite(screenshot_path, frame)
        print(f"Скриншот сохранён: {screenshot_path}")
        screenshot_count += 1

    # Показываем кадр
    cv2.imshow("Распознавание лиц", frame)
    k = cv2.waitKey(1)
    if k == ord(' '):
        screenshot_path = os.path.join(dataset_dir, f"{screenshot_count}_extra.jpg")
        cv2.imwrite(screenshot_path, frame)
        print(f"Дополнительный скриншот: {screenshot_path}")
        screenshot_count += 1
        break

cap.release()
cv2.destroyAllWindows()