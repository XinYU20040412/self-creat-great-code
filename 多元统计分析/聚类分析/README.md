# 聚类分析（课程综合实验）

这个子目录偏“完整作业流”：从数据清洗到多种聚类方法对比，再到结果导出。

## 文件职责
- [聚类分析.py](聚类分析.py)：主流程脚本，包含数据对齐、指标计算、层次聚类、K-means、可视化、结果导出。
- [clean_and_cluster.py](clean_and_cluster.py)：问卷类文本数据清洗 + 编码 + 层次聚类。
- [example43_simulation.py](example43_simulation.py)：模拟数据下系统聚类与 K-means 对比。
- [聚类分析.ipynb](聚类分析.ipynb)：Notebook 版本实验记录。
- [原始数据.csv](原始数据.csv)、[第四章-聚类分析-2019年消费.xlsx](第四章-聚类分析-2019年消费.xlsx)：样例输入数据。

## 关键算法与细节

### 1) 标准化与距离矩阵
- 先标准化，再计算欧氏/曼哈顿距离，避免量纲主导结果。
- 距离矩阵是层次聚类和可解释分析的基础。

### 2) 层次聚类
- 通过 `single/complete/ward` 对比树状图。
- 优点：结构可解释；缺点：大样本复杂度较高。

### 3) K-means
- 使用肘部法估计簇数。
- 再通过 PCA 降维可视化聚类结果。

## 复刻建议
1. 先运行 [example43_simulation.py](example43_simulation.py)，理解“算法行为”。
2. 再运行 [clean_and_cluster.py](clean_and_cluster.py)，理解“真实数据清洗难点”。
3. 最后运行 [聚类分析.py](聚类分析.py)，得到完整报告型输出。

## 示例命令
```bash
python example43_simulation.py
python clean_and_cluster.py
python 聚类分析.py
```
