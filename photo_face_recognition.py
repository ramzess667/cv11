import cv2
import os
import pickle
import face_recognition
from PIL import Image
import numpy as np

# Папка с эталонными лицами
faces_dir = "faces"
pickle_dir = "pickles"
if not os.path.exists(faces_dir):
    print("Ошибка: Создайте папку faces/ и добавьте фото.")
    exit()
if not os.path.exists(pickle_dir):
    os.makedirs(pickle_dir)


# Функция обучения модели
def train_model(faces_dir, pickle_dir):
    known_encodings = []
    known_names = []

    for filename in os.listdir(faces_dir):
        if filename.lower().endswith((".jpg", ".png")):
            name = os.path.splitext(filename)[0]
            pickle_path = os.path.join(pickle_dir, f"{name}_encodings.pickle")

            # Проверяем, есть ли уже pickle-файл
            if os.path.exists(pickle_path):
                with open(pickle_path, "rb") as f:
                    data = pickle.load(f)
                    known_encodings.extend(data["encodings"])
                    known_names.extend([data["name"]] * len(data["encodings"]))
                continue

            # Загружаем и кодируем новое изображение
            try:
                img_path = os.path.join(faces_dir, filename)
                img = Image.open(img_path).convert("RGB")
                img_array = np.array(img).astype(np.uint8)
                encodings = face_recognition.face_encodings(img_array)
                if not encodings:
                    print(f"Предупреждение: Лицо не найдено в {filename}")
                    continue

                # Сохраняем encodings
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

# Загружаем тестовое изображение
test_image_path = "test_person1.jpg"
try:
    test_image_pil = Image.open(test_image_path).convert("RGB")
    test_image = np.array(test_image_pil).astype(np.uint8)
    test_image_cv = cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR)
except Exception as e:
    print(f"Ошибка: Не удалось загрузить test_person1.jpg: {e}")
    exit()

# Находим лица
try:
    face_locations = face_recognition.face_locations(test_image)
    face_encodings = face_recognition.face_encodings(test_image, face_locations)
except Exception as e:
    print(f"Ошибка при обработке test_person1.jpg: {e}")
    exit()

# Сравниваем лица
for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
    name = "Неизвестный"
    matches = face_recognition.compare_faces(known_encodings, face_encoding)
    if True in matches:
        first_match_index = matches.index(True)
        name = known_names[first_match_index]

    # Рисуем прямоугольник и имя
    cv2.rectangle(test_image_cv, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.putText(test_image_cv, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

# Показываем результат
cv2.imshow("Распознавание лиц", test_image_cv)
while True:
    if cv2.waitKey(1) & 0xFF == ord(' '):
        break
cv2.destroyAllWindows()


day = 24
month = "октября"
year = 2025
print('Сегодня {day} {month} {year} года.')
