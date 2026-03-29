# K-means 聚类可视化

这个目录用于教学演示 K-means 的迭代过程。

## 目录内容
- [kmeans_visualize.py](kmeans_visualize.py)：手写 K-means（记录每轮中心与标签），导出帧图、GIF、惯性曲线。
- [requirements.txt](requirements.txt)：本目录运行依赖。
- [data_iris.csv](data_iris.csv)：示例数据导出。
- [kmeans_animation.gif](kmeans_animation.gif)：示例动画输出。
- [kmeans_final.png](kmeans_final.png)：最终聚类图输出。

## 快速运行
```bash
pip install -r requirements.txt
python kmeans_visualize.py --dataset iris --n_clusters 3 --save_pptx
```

## 支持的数据集
- `iris`
- `blobs`
- `moons`

## 结果输出
默认输出目录为 `outputs_kmeans/`，包含：
- `frame_*.png`：每轮迭代截图
- `kmeans_animation.gif`：聚类过程动画
- `kmeans_final.png`：最终结果图
- `kmeans_inertia.png`：惯性下降曲线
- `kmeans_summary.json`：参数与最终惯性摘要
