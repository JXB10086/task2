import sys
sys.path.insert(0, r'F:\winoptimizeDir\Desktop\简相彪_task2\ml-practice')
from make_nb import make_notebook

cells = [
    ("markdown", """# 逻辑回归 (Logistic Regression)

本 notebook 手动实现逻辑回归（二分类），包括 Sigmoid 函数、交叉熵损失和梯度下降优化，并与 sklearn 实现进行对比。

**核心公式：**
- Sigmoid 函数：$\\sigma(z) = \\frac{1}{1 + e^{-z}}$
- 交叉熵损失：$\\mathcal{L}(\\mathbf{w}, b) = -\\frac{1}{n}\\sum_{i=1}^{n}\\left[y_i \\log(\\hat{y}_i) + (1-y_i)\\log(1-\\hat{y}_i)\\right]$
- 梯度下降更新：
  - $\\nabla_{\\mathbf{w}}\\mathcal{L} = \\frac{1}{n}\\mathbf{X}^\\top(\\hat{\\mathbf{y}} - \\mathbf{y})$
  - $\\nabla_b\\mathcal{L} = \\frac{1}{n}\\sum(\\hat{y}_i - y_i)$"""),

    ("code", """import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
%matplotlib inline"""),

    ("markdown", """## 1. 生成数据

使用 `make_classification` 生成二分类数据，选取 2 个特征以便可视化决策边界。"""),

    ("code", """np.random.seed(42)

X, y = make_classification(
    n_samples=300,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    class_sep=1.2,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"训练集: {X_train.shape[0]} 样本")
print(f"测试集: {X_test.shape[0]} 样本")
print(f"类别分布: 类别0={np.sum(y==0)}, 类别1={np.sum(y==1)}")"""),

    ("markdown", """## 2. 手动实现逻辑回归

### Sigmoid 函数

将线性输出映射到概率区间 $(0, 1)$：

$$\\sigma(z) = \\frac{1}{1 + e^{-z}}$$

### 交叉熵损失

衡量预测概率与真实标签之间的差异：

$$\\mathcal{L} = -\\frac{1}{n}\\sum_{i=1}^{n}\\left[y_i \\log(\\hat{y}_i) + (1-y_i)\\log(1-\\hat{y}_i)\\right]$$

### 梯度下降

对权重和偏置分别求梯度并迭代更新。"""),

    ("code", """class LogisticRegressionManual:
    \"\"\"手动实现逻辑回归 —— 梯度下降优化\"\"\"

    def __init__(self, lr=0.1, n_iters=1000, eps=1e-15):
        self.lr = lr
        self.n_iters = n_iters
        self.eps = eps
        self.loss_history = []

    def _sigmoid(self, z):
        # 数值稳定的 sigmoid
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _cross_entropy(self, y_true, y_pred):
        y_pred = np.clip(y_pred, self.eps, 1 - self.eps)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.loss_history = []

        for i in range(self.n_iters):
            z = X @ self.w + self.b
            y_pred = self._sigmoid(z)

            # 梯度
            dw = (1 / n_samples) * X.T @ (y_pred - y)
            db = (1 / n_samples) * np.sum(y_pred - y)

            # 更新参数
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # 记录损失
            loss = self._cross_entropy(y, y_pred)
            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):
        z = X @ self.w + self.b
        return self._sigmoid(z)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

# 训练手动模型
manual_model = LogisticRegressionManual(lr=0.1, n_iters=2000)
manual_model.fit(X_train, y_train)
y_pred_manual = manual_model.predict(X_test)

print(f"学习到的权重: {manual_model.w}")
print(f"学习到的偏置: {manual_model.b:.4f}")
print(f"手动实现 — 准确率: {accuracy_score(y_test, y_pred_manual):.4f}")"""),

    ("markdown", """## 3. sklearn 实现对比"""),

    ("code", """# sklearn 逻辑回归
sk_model = LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42)
sk_model.fit(X_train, y_train)
y_pred_sk = sk_model.predict(X_test)

print(f"sklearn 权重: {sk_model.coef_[0]}")
print(f"sklearn 偏置: {sk_model.intercept_[0]:.4f}")
print(f"sklearn — 准确率: {accuracy_score(y_test, y_pred_sk):.4f}")

# 对比
print("\\n===== 方法对比 =====")
print(f"{'方法':<20} {'准确率':>10}")
print("-" * 32)
for name, y_pred in [("手动实现", y_pred_manual), ("sklearn", y_pred_sk)]:
    print(f"{name:<20} {accuracy_score(y_test, y_pred):>10.4f}")

print("\\n===== 手动实现 分类报告 =====")
print(classification_report(y_test, y_pred_manual, target_names=['类别0', '类别1']))"""),

    ("markdown", """## 4. 可视化分析"""),

    ("code", """fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# (1) 决策边界 — 手动实现
ax = axes[0]
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))
grid = np.c_[xx.ravel(), yy.ravel()]

# 手动模型的概率输出
Z_manual = manual_model.predict_proba(grid).reshape(xx.shape)
ax.contourf(xx, yy, Z_manual, levels=[0, 0.5, 1], alpha=0.3, colors=['#FF9999', '#99CCFF'])
ax.contour(xx, yy, Z_manual, levels=[0.5], colors='black', linewidths=2, linestyles='--')
ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='RdBu_r', edgecolor='k', s=40)
ax.set_xlabel('$x_1$', fontsize=12)
ax.set_ylabel('$x_2$', fontsize=12)
ax.set_title('手动实现 — 决策边界', fontsize=13)

# (2) 损失曲线
ax = axes[1]
ax.plot(manual_model.loss_history, color='steelblue', linewidth=1.5)
ax.set_xlabel('迭代次数', fontsize=12)
ax.set_ylabel('交叉熵损失', fontsize=12)
ax.set_title('梯度下降 — 损失收敛曲线', fontsize=13)
ax.grid(True, alpha=0.3)

# (3) 混淆矩阵 — 手动实现
ax = axes[2]
cm = confusion_matrix(y_test, y_pred_manual)
disp = ConfusionMatrixDisplay(cm, display_labels=['类别0', '类别1'])
disp.plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('混淆矩阵（手动实现）', fontsize=13)

plt.tight_layout()
plt.savefig('02_logistic_regression.png', dpi=150, bbox_inches='tight')
plt.show()
print("图片已保存: 02_logistic_regression.png")"""),

    ("markdown", """## 5. 结果分析

**关键结论：**

1. **手动实现 vs sklearn**：两者在准确率上非常接近。sklearn 使用 L-BFGS 优化器（二阶优化），收敛速度更快且不需要手动调节学习率。

2. **Sigmoid 函数的作用**：将线性输出 $z = \\mathbf{w}^\\top\\mathbf{x} + b$ 映射到 $(0,1)$ 概率区间，使模型输出具有概率意义。

3. **交叉熵损失**：相比 MSE，交叉熵损失对分类任务更加合适——它在预测错误时梯度更大，避免了 sigmoid 饱和导致的梯度消失问题。

4. **决策边界**：逻辑回归的决策边界是线性的（直线），这是线性分类器的固有特性。对于非线性可分的数据，需要引入多项式特征或核方法。

5. **超参数影响**：
   - 学习率 $\\eta$：过大导致震荡甚至发散，过小导致收敛缓慢
   - 迭代次数：需要足够多以使损失收敛
   - 阈值（默认 0.5）：可以根据业务需求调整以平衡精确率和召回率"""),
]

make_notebook(cells, r'F:\winoptimizeDir\Desktop\简相彪_task2\ml-practice\02_逻辑回归.ipynb')
