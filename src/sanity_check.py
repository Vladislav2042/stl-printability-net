

import trimesh
import open3d as o3d
import numpy as np
import torch

print("Trimesh:", trimesh.__version__)
print("Open3D:", o3d.__version__)
print("PyTorch:", torch.__version__)
print("CUDA доступен:", torch.cuda.is_available())


def load_and_prepare(file_path, num_points=2048):
    try:
        mesh = trimesh.load(file_path)
        print(f"Модель: {mesh.vertices.shape[0]} вершин, {mesh.faces.shape[0]} граней")

        if not mesh.is_watertight:
            print("→ не watertight (есть дыры)")
        if not mesh.is_volume:
            print("→ нулевой объём")

        # Sample points
        points, _ = trimesh.sample.sample_surface(mesh, num_points)

        # Нормализация
        points -= points.mean(axis=0)
        points /= np.max(np.abs(points)) + 1e-6

        # В PyTorch тензор (формат для PointNet: [batch, channels, points])
        tensor = torch.from_numpy(points).float().unsqueeze(0).transpose(1, 2)  # [1, 3, 2048]

        print("Готов тензор для PointNet:", tensor.shape)
        return tensor

    except Exception as e:
        print("Ошибка:", e)
        return None


# Тест — замени путь на реальный STL-файл
if __name__ == "__main__":
    file = r"D:\Print Bed Scraper - Thinner - 7292108\files\UC_Scraper.stl"
    tensor = load_and_prepare(file)
    if tensor is not None:
        print("\nВсё готово к запуску PointNet inference!")
# ------------------ PointNet inference ------------------

import torch.nn as nn
import torch.nn.functional as F

class PointNetCls(nn.Module):
    def __init__(self, k=2):  # k=2 для printable / non-printable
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
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        x = F.relu(self.bn4(self.fc1(x)))
        x = self.dropout(F.relu(self.bn5(self.fc2(x))))
        x = self.fc3(x)
        return F.log_softmax(x, dim=1)  # или softmax, если хочешь вероятности

# Создаём модель
model = PointNetCls(k=2)
model.eval()

# Твой тензор из предыдущего кода (уже есть)
# tensor = ... [1, 3, 2048]

with torch.no_grad():
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)
    printable_score = probs[0][1].item()  # вероятность класса 1 (printable)
    print(f"AI printable score: {printable_score:.3f}")
    print("Вердикт:", "Скорее printable" if printable_score > 0.6 else "Вероятны проблемы")