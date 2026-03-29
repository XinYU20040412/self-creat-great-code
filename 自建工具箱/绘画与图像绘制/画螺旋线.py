# -*- coding: utf-8 -*-
"""
Created on Sun Nov 10 00:36:53 2024

@author: ASUS
"""

import turtle

# 创建海龟对象
t = turtle.Turtle()
t.speed(0)  # 设置最快速度
colors = ["red", "orange", "black", "green", "blue", "purple"]

# 绘制彩色螺旋
for i in range(360):
    t.pencolor(colors[i % 6])  # 循环使用颜色
    t.forward(i * 3 / 5 + i)  # 向前移动
    t.left(59)  # 向左转59度

# 保持窗口直到点击
turtle.done()
