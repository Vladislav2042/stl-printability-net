# train_thingi.py
# Обучение PointNet на датасете good/bad моделей (printable / non-printable)
# Запуск: python train_thingi.py
# Требования: Trimesh, Open3D, PyTorch, tqdm (pip install tqdm)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np
from tqdm import tqdm
import trimesh

# ======================
# ТВОЯ ФУНКЦИЯ ЗАГРУЗКИ (ВСТАВЬ СВОЮ ПОЛНОСТЬЮ ИЗ test_pointcloud.py)
# ======================
def load_and_prepare(file_path, num_points=2048):
    """
    Загружает 3D-модель → point cloud → тензор [3, N]
    Возвращает torch.Tensor или None при ошибке
    """
    try:
        mesh = trimesh.load(file_path)
        print(f"Загружена: {os.path.basename(file_path)} — {mesh.vertices.shape[0]} вершин")

        # Базовые проверки (можно расширить)
        if not mesh.is_watertight:
            print("  Warning: не watertight")
        if not mesh.is_volume:
            print("  Warning: нулевой объём")

        points, _ = trimesh.sample.sample_surface(mesh, num_points)
        points -= points.mean(axis=0)
        points /= np.max(np.abs(points)) + 1e-6

        # Тензор [3, N] — формат PointNet
        tensor = torch.from_numpy(points).float().transpose(0, 1)
        return tensor

    except Exception as e:
        print(f"Ошибка загрузки {os.path.basename(file_path)}: {e}")
        return None

# ======================
# Датасет
# ======================
class PrintableDataset(Dataset):
    def __init__(self, root_dir='dataset', num_points=2048):
        self.files = []
        self.labels = []  # 0 = bad, 1 = good

        for label, subdir in enumerate(['bad', 'good']):
            path = os.path.join(root_dir, subdir)
            if not os.path.exists(path):
                continue
            for f in os.listdir(path):
                if f.lower().endswith(('.stl', '.obj')):
                    self.files.append(os.path.join(path, f))
                    self.labels.append(label)

        self.num_points = num_points
        print(f"Датасет загружен: {len(self.files)} моделей")
        print(f"  bad: {self.labels.count(0)}")
        print(f"  good: {self.labels.count(1)}")

        if len(self.files) == 0:
            raise ValueError("Датасет пустой! Проверь папки dataset/good и dataset/bad")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        label = self.labels[idx]
        points = load_and_prepare(file_path, self.num_points)
        if points is None:
            # fallback — нулевой тензор, чтобы не падало обучение
            points = torch.zeros(3, self.num_points)
        return points, torch.tensor(label, dtype=torch.long)

# ======================
# Модель PointNet
# ======================
class PointNetCls(nn.Module):
    def __init__(self, k=2):
        super(PointNetCls, self).__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = torch.max(x, 2, keepdim=True)[0].view(-1, 1024)
        x = torch.relu(self.bn4(self.fc1(x)))
        x = self.dropout(torch.relu(self.bn5(self.fc2(x))))
        x = self.fc3(x)
        return x  # возвращаем logits

# ======================
# Основной запуск
# ======================
if __name__ == "__main__":
    # Настройки (можно менять)
    num_points = 2048
    batch_size = 16          # на CPU 8–16, на GPU 32–128
    epochs = 20              # для начала хватит, потом можно 50+
    lr = 0.001
    save_path = "pointnet_printable.pth"

    # Устройство
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение на устройстве: {device}")

    # Датасет + лоадер
    dataset = PrintableDataset(num_points=num_points)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)  # num_workers=0 на Windows

    # Модель, оптимизатор, loss
    model = PointNetCls(k=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        progress = tqdm(loader, desc=f"Эпоха {epoch+1}/{epochs}")
        for points, labels in progress:
            points = points.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(points)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            progress.set_postfix(loss=f"{running_loss/(progress.n+1):.4f}")

        avg_loss = running_loss / len(loader)
        acc = 100 * correct / total if total > 0 else 0
        print(f"Эпоха {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {acc:.2f}%")

        # Сохраняем лучшую модель
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), save_path)
            print(f"Сохранена лучшая модель: {acc:.2f}% → {save_path}")

    print(f"\nОбучение завершено! Лучшая accuracy: {best_acc:.2f}%")
    print(f"Модель сохранена: {save_path}")