"""Generate 12_CNN.ipynb — Convolutional Neural Network for MNIST."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from make_nb import make_notebook

cells = []

# ── 1. Title + overview ──────────────────────────────────────────
cells.append(("markdown", r"""# 实验 12：卷积神经网络（CNN）

## 概述

卷积神经网络（Convolutional Neural Network）是处理网格状数据（如图像）的深度学习模型。本实验使用 PyTorch 构建一个简单的 CNN，在 MNIST 手写数字数据集上进行训练和评估。

## 卷积运算

### 数学定义

二维卷积运算可表示为：

$$(X * K)_{i,j} = \sum_{m} \sum_{n} X_{i+m, j+n} \cdot K_{m,n}$$

其中 $X$ 为输入特征图，$K$ 为卷积核（滤波器）。

### 输出尺寸公式

$$O = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1$$

其中：
- $W$：输入尺寸
- $K$：卷积核大小
- $P$：填充（padding）
- $S$：步幅（stride）

### 本实验网络结构

```
输入: 1×28×28
  ↓
Conv2d(1, 16, 3)     → 16×26×26    (O = (28-3+0)/1 + 1 = 26)
  ↓ ReLU
MaxPool2d(2)         → 16×13×13    (O = 26/2 = 13)
  ↓
Conv2d(16, 32, 3)    → 32×11×11    (O = (13-3+0)/1 + 1 = 11)
  ↓ ReLU
MaxPool2d(2)         → 32×5×5      (O = 11/2 = 5, floor)
  ↓ Flatten
FC: 32×5×5 = 800 → 128
  ↓ ReLU
FC: 128 → 10 (10个类别)
  ↓ Softmax (CrossEntropyLoss 内置)
```

## 关键概念

- **卷积层**：通过局部连接和权值共享提取空间特征
- **池化层**：下采样，减少参数和计算量，增强平移不变性
- **全连接层**：将提取的特征映射到类别空间
"""))

# ── 2. Import libraries ──────────────────────────────────────────
cells.append(("code", """import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import itertools

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
%matplotlib inline

torch.manual_seed(42)
np.random.seed(42)
print(f"PyTorch 版本: {torch.__version__}")
print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")"""))

# ── 3. Data preparation ─────────────────────────────────────────
cells.append(("code", """# ==================== MNIST 数据集加载 ====================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST 全局均值和标准差
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True,
                                transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True,
                               transform=transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

print(f"训练集: {len(train_dataset)} 张图片")
print(f"测试集: {len(test_dataset)} 张图片")
print(f"图片大小: {train_dataset[0][0].shape}")
print(f"类别数: 10 (数字 0-9)")

# 可视化部分训练样本
fig, axes = plt.subplots(2, 10, figsize=(15, 3.5))
fig.suptitle('MNIST 训练样本示例', fontsize=14)
for i in range(2):
    for j in range(10):
        # 找一张对应数字的图片
        for idx in range(len(train_dataset)):
            img, label = train_dataset[idx]
            if label == j:
                break
        axes[i, j].imshow(img.squeeze(), cmap='gray')
        axes[i, j].set_title(f'{label}', fontsize=10)
        axes[i, j].axis('off')
plt.tight_layout()
plt.savefig('12_mnist_samples.png', dpi=150, bbox_inches='tight')
plt.show()"""))

# ── 4. Model definition ─────────────────────────────────────────
cells.append(("code", """# ==================== CNN 模型定义 ====================
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3)
        # 池化层
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 全连接层
        self.fc1 = nn.Linear(32 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)
        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        # 卷积块 1: Conv -> ReLU -> MaxPool
        x = self.pool(self.relu(self.conv1(x)))   # (B,1,28,28) -> (B,16,13,13)
        # 卷积块 2: Conv -> ReLU -> MaxPool
        x = self.pool(self.relu(self.conv2(x)))   # (B,16,13,13) -> (B,32,5,5)
        # 展平
        x = x.view(x.size(0), -1)                 # (B, 800)
        # 全连接层
        x = self.relu(self.fc1(x))                # (B, 128)
        x = self.fc2(x)                           # (B, 10)
        return x

model = SimpleCNN()
print(model)
print(f"\\n各层参数量:")
for name, param in model.named_parameters():
    print(f"  {name:20s}: {list(param.shape)} -> {param.numel()} 个参数")
print(f"\\n总参数量: {sum(p.numel() for p in model.parameters()):,}")

# 验证维度变化
dummy = torch.randn(1, 1, 28, 28)
print(f"\\n输入 shape: {dummy.shape}")
with torch.no_grad():
    out = model.conv1(dummy)
    print(f"Conv1 输出: {out.shape}")
    out = model.pool(F.relu(out))
    print(f"Pool1 输出: {out.shape}")
    out = model.conv2(out)
    print(f"Conv2 输出: {out.shape}")
    out = model.pool(F.relu(out))
    print(f"Pool2 输出: {out.shape}")
    out = out.view(1, -1)
    print(f"Flatten:    {out.shape}")"""))

# ── Training ─────────────────────────────────────────────────────
cells.append(("code", """# ==================== 模型训练 ====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5
train_losses = []
train_accs = []
test_accs = []

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * data.size(0)
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

    train_loss = running_loss / total
    train_acc = correct / total
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # 测试
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            test_total += target.size(0)
            test_correct += predicted.eq(target).sum().item()
    test_acc = test_correct / test_total
    test_accs.append(test_acc)

    print(f"Epoch {epoch+1}/{epochs} | "
          f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.4f} | "
          f"测试准确率: {test_acc:.4f}")

print(f"\\n最终测试准确率: {test_accs[-1]:.4f}")"""))

# ── 5. Evaluation and visualization ─────────────────────────────
cells.append(("code", """# ==================== 训练曲线 ====================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# (a) 损失曲线
axes[0].plot(range(1, epochs+1), train_losses, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('交叉熵损失', fontsize=12)
axes[0].set_title('(a) 训练损失曲线', fontsize=13)
axes[0].grid(True, alpha=0.3)
for i, v in enumerate(train_losses):
    axes[0].annotate(f'{v:.3f}', (i+1, v), textcoords="offset points",
                     xytext=(0, 10), ha='center', fontsize=9)

# (b) 准确率曲线
axes[1].plot(range(1, epochs+1), train_accs, 'bo-', label='训练准确率',
             linewidth=2, markersize=8)
axes[1].plot(range(1, epochs+1), test_accs, 'rs-', label='测试准确率',
             linewidth=2, markersize=8)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('准确率', fontsize=12)
axes[1].set_title('(b) 准确率曲线', fontsize=13)
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(0.9, 1.01)

plt.tight_layout()
plt.savefig('12_training_curves.png', dpi=150, bbox_inches='tight')
plt.show()"""))

cells.append(("code", """# ==================== 样本预测可视化 ====================
model.eval()
# 取一批测试图片做预测
sample_data, sample_targets = next(iter(test_loader))
sample_data = sample_data[:25].to(device)
sample_targets = sample_targets[:25]

with torch.no_grad():
    outputs = model(sample_data)
    _, predicted = outputs.cpu().max(1)

fig, axes = plt.subplots(5, 5, figsize=(12, 12))
fig.suptitle('CNN 预测结果（绿=正确，红=错误）', fontsize=14)
for i in range(25):
    row, col = i // 5, i % 5
    img = sample_data[i].cpu().squeeze()
    # 反归一化以便显示
    img = img * 0.3081 + 0.1307
    img = img.clamp(0, 1)
    axes[row, col].imshow(img, cmap='gray')
    true_label = sample_targets[i].item()
    pred_label = predicted[i].item()
    color = 'green' if pred_label == true_label else 'red'
    axes[row, col].set_title(f'预测:{pred_label} 真实:{true_label}',
                              fontsize=9, color=color)
    axes[row, col].axis('off')
plt.tight_layout()
plt.savefig('12_predictions.png', dpi=150, bbox_inches='tight')
plt.show()"""))

cells.append(("code", """# ==================== 混淆矩阵 ====================
model.eval()
all_preds = []
all_targets = []

with torch.no_grad():
    for data, target in test_loader:
        data = data.to(device)
        output = model(data)
        _, predicted = output.cpu().max(1)
        all_preds.extend(predicted.numpy())
        all_targets.extend(target.numpy())

all_preds = np.array(all_preds)
all_targets = np.array(all_targets)

# 绘制混淆矩阵
cm = confusion_matrix(all_targets, all_preds)

fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
plt.colorbar(im, ax=ax)

tick_marks = np.arange(10)
ax.set_xticks(tick_marks)
ax.set_xticklabels(tick_marks, fontsize=12)
ax.set_yticks(tick_marks)
ax.set_yticklabels(tick_marks, fontsize=12)

# 在单元格中标注数字
thresh = cm.max() / 2.0
for i, j in itertools.product(range(10), range(10)):
    ax.text(j, i, format(cm[i, j], 'd'),
            ha="center", va="center", fontsize=10,
            color="white" if cm[i, j] > thresh else "black")

ax.set_xlabel('预测标签', fontsize=13)
ax.set_ylabel('真实标签', fontsize=13)
ax.set_title('混淆矩阵', fontsize=14)
plt.tight_layout()
plt.savefig('12_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

print("\\n分类报告:")
print(classification_report(all_targets, all_preds,
                            target_names=[str(i) for i in range(10)]))"""))

cells.append(("code", """# ==================== 卷积核可视化 ====================
# 可视化第一层卷积核（学习到的滤波器）
filters = model.conv1.weight.data.cpu()  # shape: (16, 1, 3, 3)

fig, axes = plt.subplots(2, 8, figsize=(14, 4))
fig.suptitle('第一层卷积核（Conv1: 16个 3×3 滤波器）', fontsize=14)
for i in range(16):
    row, col = i // 8, i % 8
    filt = filters[i, 0].numpy()
    axes[row, col].imshow(filt, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[row, col].set_title(f'F{i+1}', fontsize=9)
    axes[row, col].set_xticks([])
    axes[row, col].set_yticks([])
plt.tight_layout()
plt.savefig('12_conv_filters.png', dpi=150, bbox_inches='tight')
plt.show()

# 展示中间特征图
print("\\n中间特征图可视化（取 1 张测试图片）：")
sample_img = sample_data[0:1].cpu()  # (1, 1, 28, 28)

fig, axes = plt.subplots(3, 8, figsize=(16, 7))

# 第一行：输入 + Conv1 前 7 个通道
axes[0, 0].imshow(sample_img.squeeze(), cmap='gray')
axes[0, 0].set_title('输入', fontsize=10)
axes[0, 0].axis('off')

with torch.no_grad():
    feat1 = F.relu(model.conv1(sample_img.to(device)))  # (1, 16, 26, 26)
    feat1 = feat1.cpu()

for i in range(7):
    axes[0, i+1].imshow(feat1[0, i], cmap='viridis')
    axes[0, i+1].set_title(f'Conv1-F{i+1}', fontsize=9)
    axes[0, i+1].axis('off')

# 第二行：Pool1 + Conv2 的前 7 个通道
with torch.no_grad():
    pool1 = model.pool(feat1.to(device))   # (1, 16, 13, 13)
    feat2 = F.relu(model.conv2(pool1))      # (1, 32, 11, 11)
    feat2 = feat2.cpu()

for i in range(8):
    axes[1, i].imshow(feat2[0, i], cmap='viridis')
    axes[1, i].set_title(f'Conv2-F{i+1}', fontsize=9)
    axes[1, i].axis('off')

# 第三行：Pool2 特征图
with torch.no_grad():
    pool2 = model.pool(feat2.to(device))   # (1, 32, 5, 5)
    pool2 = pool2.cpu()

for i in range(8):
    axes[2, i].imshow(pool2[0, i], cmap='viridis')
    axes[2, i].set_title(f'Pool2-F{i+1}', fontsize=9)
    axes[2, i].axis('off')

fig.suptitle('特征图可视化（不同层的输出）', fontsize=14)
plt.tight_layout()
plt.savefig('12_feature_maps.png', dpi=150, bbox_inches='tight')
plt.show()"""))

# ── 6. Results analysis ─────────────────────────────────────────
cells.append(("markdown", r"""## 结果分析

### 1. 网络结构总结

| 层 | 类型 | 输出尺寸 | 参数量 |
|----|------|----------|--------|
| Conv1 | Conv2d(1,16,3) | 16×26×26 | 160 |
| Pool1 | MaxPool2d(2) | 16×13×13 | 0 |
| Conv2 | Conv2d(16,32,3) | 32×11×11 | 4,640 |
| Pool2 | MaxPool2d(2) | 32×5×5 | 0 |
| FC1 | Linear(800,128) | 128 | 102,528 |
| FC2 | Linear(128,10) | 10 | 1,290 |
| **总计** | | | **~108,618** |

### 2. 关键发现

- **卷积核可视化**：第一层卷积核学习到了边缘检测、角点检测等基础特征。
- **特征图可视化**：从 Conv1 到 Conv2，特征图逐渐从底层边缘特征抽象为更高级的语义特征。
- **混淆矩阵**：CNN 在大多数数字上有很高的准确率，容易混淆的数字对通常是形状相似的（如 4/9、3/8）。
- **训练效率**：仅 5 个 epoch 就能达到 >98% 的测试准确率，说明 MNIST 简单且 CNN 特征提取能力强。

### 3. 卷积运算的优势

- **局部连接**：每个神经元只与输入的局部区域相连，适合提取局部特征。
- **权值共享**：同一个卷积核在整个输入上滑动，大幅减少参数量。
- **平移不变性**：通过卷积和池化，网络对输入的平移具有一定的鲁棒性。

### 4. 思考题

- 如何进一步提升模型性能？（提示：数据增强、Dropout、学习率调度）
- 如果将卷积核大小从 3×3 改为 5×5 或 7×7，对参数量和性能有何影响？
- 对比 CNN 和 MLP 在图像分类任务上的差异，CNN 的优势体现在哪里？
"""))

OUT = os.path.join(r"F:\winoptimizeDir\Desktop\简相彪_task2\ml-practice", "12_CNN.ipynb")
make_notebook(cells, OUT)
