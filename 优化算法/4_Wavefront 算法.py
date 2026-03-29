# -*- coding: utf-8 -*-
"""
Created on Wed Apr  2 23:42:11 2025

@author: ASUS
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# 迷宫定义 (0=通路, 1=墙)
maze = np.array([
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
    [0, 1, 1, 1, 0, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 0, 1, 1, 1, 0, 1, 0, 1],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 1, 1, 1, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 1, 1, 1, 0]
])

start = (0, 0)
goal = (9, 9)
rows, cols = maze.shape
# 初始化距离矩阵和队列
distance = np.full_like(maze, -1, dtype=int)
queue = deque()
distance[goal] = 0
queue.append(goal)

# 定义移动方向 (上、下、左、右)
directions = [(-1,0), (1,0), (0,-1), (0,1)]

# 执行Wavefront扩散
while queue:
    x, y = queue.popleft()
    for dx, dy in directions:
        nx, ny = x + dx, y + dy
        if 0 <= nx < rows and 0 <= ny < cols:
            if maze[nx, ny] == 0 and distance[nx, ny] == -1:
                distance[nx, ny] = distance[x, y] + 1
                queue.append((nx, ny))
# 检查是否可达
if distance[start] == -1:
    print("目标不可达！")
else:
    # 回溯路径
    path = []
    current = start
    while current != goal:
        path.append(current)
        x, y = current
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < rows and 0 <= ny < cols:
                if distance[nx, ny] == distance[x, y] - 1:
                    current = (nx, ny)
                    break
    path.append(goal)
 # 创建可视化矩阵
visualization = np.zeros((rows, cols, 3))
visualization[maze == 1] = [0, 0, 0]    # 墙=黑色
visualization[maze == 0] = [1, 1, 1]    # 通路=白色

# 标记路径
for (x, y) in path:
    visualization[x, y] = [0, 0, 1]     # 路径=蓝色

# 标记起点和终点
visualization[start] = [0, 1, 0]        # 起点=绿色
visualization[goal] = [1, 0, 0]         # 终点=红色

# 绘制结果
plt.figure(figsize=(8, 8))
plt.imshow(visualization, interpolation='nearest')
plt.xticks([]), plt.yticks([])
plt.show()