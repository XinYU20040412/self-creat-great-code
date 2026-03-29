# -*- coding: utf-8 -*-
"""
Created on Mon Aug 12 15:46:02 2024

@author: ASUS
"""



'''三次样条插值可以使用 scipy.interpolate 库中的 CubicSpline 或 InterpolatedUnivariateSpline 进行实现'''
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt

# 原始数据点
x = np.array([1, 2, 3, 4, 5])
y = np.array([2.2, 2.8, 3.6, 4.5, 5.1])

# 创建三次样条插值函数
cs = CubicSpline(x, y)

# 生成插值数据点
x_interp = np.linspace(x.min(), x.max(), 100)
y_interp = cs(x_interp)

# 绘制原始数据点和插值结果
plt.scatter(x, y, color='blue', label='Original Data')
plt.plot(x_interp, y_interp, color='red', label='Cubic Spline Interpolation')
plt.legend()
plt.show()
'''整个一起插值拟合'''
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt

# 原始数据点
x = np.array([1, 2, 3, 4, 5])
y = np.array([2.2, 2.8, 3.6, 4.5, 5.1])

# 创建三次样条插值函数
cs = CubicSpline(x, y)

# 生成插值数据点
x_interp = np.linspace(x.min(), x.max(), 100)
y_interp = cs(x_interp)

# 对插值结果进行线性拟合
coefficients = np.polyfit(x_interp, y_interp, deg=3)
poly = np.poly1d(coefficients)

# 生成拟合数据点
y_fit = poly(x_interp)

# 绘图
plt.scatter(x, y, color='blue', label='Original Data')
plt.plot(x_interp, y_interp, color='red', label='Cubic Spline Interpolation')
plt.plot(x_interp, y_fit, color='green', linestyle='--', label='Polynomial Fit')
plt.legend()
plt.show()

print("Fitted Polynomial Coefficients:", coefficients)
