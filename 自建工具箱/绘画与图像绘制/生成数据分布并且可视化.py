import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles, make_blobs, make_classification

# 设置中文显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 生成并可视化各类非线性数据
def plot_nonlinear_data():
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()  # 转为一维数组方便索引

    # 1. 异或问题（XOR）
    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_xor = np.array([0, 1, 1, 0])  # 异或标签：相同为0，不同为1
    axes[0].scatter(X_xor[:, 0], X_xor[:, 1], c=y_xor, cmap=plt.cm.Paired, s=100)
    axes[0].set_title("1. 异或问题（XOR）")
    axes[0].set_xlabel("特征1")
    axes[0].set_ylabel("特征2")

    # 2. 环形分布（同心圆）
    X_circles, y_circles = make_circles(n_samples=300, noise=0.1, factor=0.5, random_state=42)
    axes[1].scatter(X_circles[:, 0], X_circles[:, 1], c=y_circles, cmap=plt.cm.Paired, s=50)
    axes[1].set_title("2. 环形分布（同心圆）")
    axes[1].set_xlabel("特征1")
    axes[1].set_ylabel("特征2")

    # 3. 半月形分布（半 moons）
    X_moons, y_moons = make_moons(n_samples=300, noise=0.1, random_state=42)
    axes[2].scatter(X_moons[:, 0], X_moons[:, 1], c=y_moons, cmap=plt.cm.Paired, s=50)
    axes[2].set_title("3. 半月形分布")
    axes[2].set_xlabel("特征1")
    axes[2].set_ylabel("特征2")

    # 4. 螺旋分布（手动生成）
    def make_spirals(n_samples=300, noise=0.1, random_state=42):
        np.random.seed(random_state)
        n = np.sqrt(np.random.rand(n_samples, 1)) * 360 * (2 * np.pi) / 360
        d1x = -np.cos(n) * n + np.random.rand(n_samples, 1) * noise
        d1y = np.sin(n) * n + np.random.rand(n_samples, 1) * noise
        X = np.vstack((np.hstack((d1x, d1y)), np.hstack((-d1x, -d1y))))
        y = np.hstack((np.zeros(n_samples), np.ones(n_samples)))
        return X, y
    X_spirals, y_spirals = make_spirals(n_samples=150, noise=0.5, random_state=42)
    axes[3].scatter(X_spirals[:, 0], X_spirals[:, 1], c=y_spirals, cmap=plt.cm.Paired, s=50)
    axes[3].set_title("4. 螺旋分布")
    axes[3].set_xlabel("特征1")
    axes[3].set_ylabel("特征2")

    # 5. 多簇分布（交错簇）
    X_blobs, y_blobs = make_blobs(
        n_samples=[150, 150, 150, 150],  # 4个簇，两类各2个簇
        centers=[[2, 2], [5, 5], [2, 5], [5, 2]],  # 簇中心交错分布
        cluster_std=0.6,
        random_state=42
    )
    y_blobs = np.where(y_blobs < 2, 0, 1)  # 前2个簇为类别0，后2个为类别1
    axes[4].scatter(X_blobs[:, 0], X_blobs[:, 1], c=y_blobs, cmap=plt.cm.Paired, s=50)
    axes[4].set_title("5. 多簇交错分布")
    axes[4].set_xlabel("特征1")
    axes[4].set_ylabel("特征2")

    # 6. 正弦曲线分隔分布（手动生成）
    def make_sin_sep(n_samples=300, noise=0.2, random_state=42):
        np.random.seed(random_state)
        x = np.linspace(-np.pi, np.pi, n_samples)
        y = np.sin(x) + np.random.normal(0, noise, n_samples)  # 正弦曲线加噪声
        # 类别：曲线上方为1，下方为0
        labels = np.where(y > np.sin(x), 1, 0)
        # 构造二维特征（x为特征1，y为特征2）
        X = np.column_stack((x, y))
        return X, labels
    X_sin, y_sin = make_sin_sep(n_samples=300, noise=0.3, random_state=42)
    axes[5].scatter(X_sin[:, 0], X_sin[:, 1], c=y_sin, cmap=plt.cm.Paired, s=50)
    axes[5].plot(np.linspace(-np.pi, np.pi, 100), np.sin(np.linspace(-np.pi, np.pi, 100)), 'r--')  # 绘制分隔曲线
    axes[5].set_title("6. 正弦曲线分隔分布")
    axes[5].set_xlabel("特征1")
    axes[5].set_ylabel("特征2")

    plt.tight_layout()
    plt.show()

# 运行代码生成并显示数据
if __name__ == "__main__":
    plot_nonlinear_data()
