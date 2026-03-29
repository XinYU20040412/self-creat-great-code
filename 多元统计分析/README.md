# 多元统计分析

本目录聚焦多元数据分析与聚类建模，强调“统计解释 + 算法复现 + 可视化输出”。

## 目录职责
- [k-means算法](k-means算法/README.md)：K-means 迭代过程可视化与教学动画。
- [聚类分析](聚类分析/README.md)：课程作业级综合聚类分析流程（预处理、距离矩阵、层次聚类、K-means）。
- [高斯混合_EM.py](高斯混合_EM.py)：从零实现 GMM-EM（软聚类）。
- [鲁棒PCA_ADMM.py](鲁棒PCA_ADMM.py)：低秩+稀疏分解（抗离群点）。
- [作业.ipynb](作业.ipynb)、[多元统计分析副本.ipynb](多元统计分析副本.ipynb)：学习笔记与实验过程。

## 数学主线

### 1) K-means（硬聚类）
目标函数：
\[
\min_{\{C_k\}} \sum_{k=1}^{K}\sum_{x_i\in C_k} \|x_i-\mu_k\|_2^2
\]
核心迭代：
1. 固定中心分配样本。
2. 固定分配更新中心。

对应实现：
- [kmeans_visualize.py](k-means算法/kmeans_visualize.py)

### 2) GMM-EM（软聚类）
概率模型：
\[
p(x)=\sum_{k=1}^{K}\pi_k\,\mathcal{N}(x\mid\mu_k,\Sigma_k)
\]
EM 两步：
- E-step：计算责任度 \(\gamma_{ik}\)。
- M-step：更新 \(\pi_k,\mu_k,\Sigma_k\)。

对应实现：
- [高斯混合_EM.py](高斯混合_EM.py)

### 3) Robust PCA（低秩分解）
优化模型：
\[
\min_{L,S} \|L\|_* + \lambda\|S\|_1,\quad s.t.\ M=L+S
\]
适合“主体结构 + 稀疏异常”数据。

对应实现：
- [鲁棒PCA_ADMM.py](鲁棒PCA_ADMM.py)

## 初学者复刻路径
1. 跑 K-means 教学脚本，看迭代收敛。
2. 跑 GMM-EM，理解软聚类与概率分配。
3. 跑 Robust PCA，理解异常分解思想。

## 运行命令
```bash
python k-means算法/kmeans_visualize.py --dataset iris --n_clusters 3
python 高斯混合_EM.py --k 3 --iters 100
python 鲁棒PCA_ADMM.py --m 80 --n 60 --rank 4
```
