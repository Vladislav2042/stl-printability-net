# test_own_models.py
# Тестирование обученной PointNet на своих моделях

import torch
import os
from train_pointnet import PointNetCls, load_and_prepare  # импортируем модель и функцию загрузки

# Настройки
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = os.path.join("weights", "pointnet_printable.pth")  # путь к обученной модели
test_folder = "test_models"  # папка с твоими моделями (запускать из корня репозитория)

# Загружаем модель
model = PointNetCls(k=2).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print(f"Модель загружена с {model_path} на устройстве {device}")

# Тестируем все файлы в папке
print("\n" + "="*60)
print("Тест на своих моделях")
print("="*60)

for filename in os.listdir(test_folder):
    if not filename.lower().endswith(('.stl', '.obj')):
        continue

    file_path = os.path.join(test_folder, filename)
    print(f"\nМодель: {filename}")

    points = load_and_prepare(file_path)
    if points is None:
        print("  → Не удалось загрузить модель")
        continue

    points = points.unsqueeze(0).to(device)  # [1, 3, N]

    with torch.no_grad():
        logits = model(points)
        probs = torch.softmax(logits, dim=1)
        printable_score = probs[0][1].item()  # вероятность класса good (printable)

    verdict = "Скорее printable" if printable_score > 0.7 else "Вероятны проблемы"
    print(f"  AI-score printable: {printable_score:.3f} → {verdict}")