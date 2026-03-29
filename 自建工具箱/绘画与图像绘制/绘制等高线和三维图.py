# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 23:36:47 2025

@author: ASUS
"""

import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 定义符号变量和目标函数
x, y = sp.symbols('x y')
f = (x**2 + y - 11)**2 + (x + y**2 - 7)**2  # Himmelblau函数

# 计算偏导数
df_dx = sp.diff(f, x)
df_dy = sp.diff(f, y)

# 将符号表达式转换为数值函数
f_func = sp.lambdify((x, y), f, 'numpy')
df_dx_func = sp.lambdify((x, y), df_dx, 'numpy')
df_dy_func = sp.lambdify((x, y), df_dy, 'numpy')

# 梯度下降算法
def gradient_descent(start_point, learning_rate, iterations):
    path = [start_point]
    current_point = start_point.copy()
    
    for _ in range(iterations):
        grad_x = df_dx_func(current_point[0], current_point[1])
        grad_y = df_dy_func(current_point[0], current_point[1])
        current_point -= learning_rate * np.array([grad_x, grad_y])
        path.append(current_point.copy())
    
    return np.array(path)

# 参数设置
initial_point = np.array([0.0, 0.0])  # 初始点
lr = 0.001                            # 学习率
iters = 100                           # 迭代次数

# 执行梯度下降
path = gradient_descent(initial_point, lr, iters)

# 三维可视化
fig = plt.figure(figsize=(16, 8))
ax = fig.add_subplot(121, projection='3d')

# 生成网格数据
x_vals = np.linspace(-5, 5, 100)
y_vals = np.linspace(-5, 5, 100)
X, Y = np.meshgrid(x_vals, y_vals)
Z = f_func(X, Y)

# 绘制曲面
surf = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

# 绘制优化路径
path_z = f_func(path[:, 0], path[:, 1])
ax.plot(path[:, 0], path[:, 1], path_z, color='r', marker='o', markersize=4, linewidth=2)
ax.scatter(path[0, 0], path[0, 1], path_z[0], color='green', s=100, label='Start')
ax.scatter(path[-1, 0], path[-1, 1], path_z[-1], color='black', s=100, label='End')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('3D Gradient Descent Visualization')
ax.legend()

# 二维等高线可视化
ax2 = fig.add_subplot(122)
contour = ax2.contour(X, Y, Z, 50, cmap='viridis')
ax2.plot(path[:, 0], path[:, 1], color='r', marker='o', markersize=4, linewidth=2)
ax2.scatter(path[0, 0], path[0, 1], color='green', s=100, label='Start')
ax2.scatter(path[-1, 0], path[-1, 1], color='black', s=100, label='End')
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_title('Contour Plot with Optimization Path')
plt.colorbar(contour, ax=ax2, shrink=0.5, aspect=5)
ax2.legend()

plt.tight_layout()
plt.show()