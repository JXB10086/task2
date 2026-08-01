# 机器学习算法实践

本项目是一套面向机器学习入门的 Jupyter Notebook 实验材料，覆盖从经典监督学习、无监督学习到基础神经网络的 12 个主题。每个实验围绕“原理说明 → 手动实现 → 与 `scikit-learn`/PyTorch 对照 → 可视化与结果分析”展开。
## 内容一览

| 编号 | 主题 | 主要内容 |
| --- | --- | --- |
| 01 | 线性回归 | 最小二乘闭式解、梯度下降与 sklearn 对照 |
| 02 | 逻辑回归 | Sigmoid、交叉熵、二分类与决策边界 |
| 03 | 决策树 | 基于基尼指数的 CART 分类树 |
| 04 | 朴素贝叶斯 | 高斯朴素贝叶斯与对数概率预测 |
| 05 | 支持向量机 | 基于 SGD 的线性 SVM、间隔与支持向量 |
| 06 | 随机森林 | Bootstrap、随机特征、OOB 估计与特征重要性 |
| 07 | 梯度提升 | 决策树桩拟合残差的回归模型 |
| 08 | K-Means 聚类 | Lloyd 算法、K-Means++、肘部法则与轮廓系数 |
| 09 | 层次聚类 | 凝聚型聚类、四种 linkage 与树状图 |
| 10 | PCA | 协方差矩阵、特征分解、降维与重建 |
| 11 | MLP | PyTorch 多层感知机与激活函数对比 |
| 12 | CNN | PyTorch 卷积网络在 MNIST 手写数字识别上的应用 |

实验 Notebook 位于 [`ml-practice`](ml-practice) 目录；运行产生的图表保存在 [`ml-practice/images`](ml-practice/images) 中。仓库还包含学习报告及机器学习知识点的 LaTeX/PDF 整理材料。

## 环境与运行

建议使用 Python 3.10+ 和独立虚拟环境。

```bash
git clone <repository-url>
cd <repository-directory>

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r ml-practice/requirements.txt
cd ml-practice
jupyter lab
```

随后在浏览器中按编号打开并依次运行 Notebook。大部分实验使用 `numpy`、`matplotlib`、`scikit-learn`、`scipy` 和 `seaborn`；第 11、12 个实验还需要 PyTorch 与 torchvision。若本地没有 MNIST 数据，CNN 实验首次运行会下载它，请确保网络可用并预留相应磁盘空间。

> 若只希望快速搭建核心环境，可先安装：`pip install jupyter numpy matplotlib scikit-learn scipy seaborn torch torchvision`。`requirements.txt` 记录的是本项目的完整开发环境依赖。

## 项目结构

```text
.
├── ml-practice/
│   ├── 01_线性回归.ipynb ... 12_CNN.ipynb  # 12 个实验
│   ├── images/                            # 实验生成的可视化结果
│   ├── data/MNIST/                        # CNN 使用的 MNIST 数据
│   ├── requirements.txt                   # Python 依赖
│   └── fix_savefig.py                     # 统一图表保存路径的辅助脚本
├── task2_学习报告.md
├── 机器学习入门知识点汇总.tex / .pdf
├── LICENSE
└── README.md
```


## 开源协议

本项目采用 [MIT License](LICENSE)。该协议宽松易用：你可以自由使用、复制、修改、发布、再授权或销售本项目的代码；但在副本或重要部分中必须保留原版权声明和许可声明。项目按“现状”提供，不附带任何明示或默示担保。详见 [`LICENSE`](LICENSE)。
