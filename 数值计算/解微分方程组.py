# -*- coding: utf-8 -*-
"""
Created on Tue Jul 23 17:03:39 2024

@author: ASUS
"""
#deslove解解析解





import sympy as sy

x = sy.symbols("x") # 标出x和ω为自变量并用符号'x'和'w'表示之
omega = sy.symbols("w")
f = sy.Function("f") # 函数因变量f(x)，用f表示

equation = f(x).diff(x,2) + omega**2*f(x) # 化成g(f(x),x) = 0的形式，diff是求导函数

print(sy.dsolve(equation,f(x)))
sy.pprint(sy.dsolve(equation,f(x)))# 两种输出方法，前面一个是返回的真实的dsolve返回的元组，后面是sympy库自带的格式化输出解析解的字符串







#数值解解高阶微分方程
import matplotlib.pyplot as plt
import scipy.integrate as sp
import numpy as np

#设定参数b，c初值，其实这个方程是物理学中跟钟摆重力角和摩擦力有关的一个微分方程
b = 0.25
c = 5.0

def function(t, y):#设定两个参数，约定第一个为自变量t，第二个为相对每个方程的因变量y
    yt, zt = y #规定每个方程的因变量
    return [zt, -b * zt - c * np.sin(yt)]#返回一个向量，每一项分别是每个方程的右半部分


t = np.linspace(0, 10, 100)#规定数值解的范围
init_x = [np.pi - 0.1, 0]#规定初值，传入的是一个向量，分别是每个方程的y=0时t的取值
result = sp.odeint(function, init_x, t, tfirst=True)#解方程，注意第一个参数只填函数名不要写括号，tfirst是指是否把求导自变量作为函数第一个参数

#画图部分
plt.rcParams['font.sans-serif'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

plt.xlabel('t')
plt.ylabel('f(t)')
plt.plot(t, result[:, 0], label='f:yt')#原函数数值解
plt.plot(t, result[:, 1], label='f:zt')#一阶导
plt.legend()
plt.show()




#deslove微分方程组
import sympy as sy

t = sy.symbols("t")
x = sy.Function("x")
y = sy.Function("y")

equation = x(t).diff(t,1)-3*x(t)+2*y(t)
equation2 = y(t).diff(t,1)-2*x(t)+y(t)

print(sy.dsolve([equation,equation2], [x(t),y(t)]))
sy.pprint(sy.dsolve([equation,equation2], [x(t),y(t)]))




#龙格库塔法解微分方程组
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# 定义微分方程组
def system_of_equations(t, y):
    # y 是状态变量的向量，例如 y = [y1, y2, ..., yn]
    # 返回 dy/dt = [f1(t, y), f2(t, y), ..., fn(t, y)]
    
    dydt = np.zeros_like(y)
    
    # 例如，考虑一个简单的线性方程组
    dydt[0] = 2 * y[0] + y[1]
    dydt[1] = -3 * y[0] + y[1]
    
    return dydt

# 初始条件
y0 = [1.0, -1.0]  # 初始状态变量，例如 [y1(0), y2(0)]

# 定义时间点
t_span = (0, 10)  # 求解的时间范围

# 使用 solve_ivp 求解微分方程组
sol = solve_ivp(system_of_equations, t_span, y0, method='RK45')

# 打印解
print(sol.y)

# 绘制结果示例
plt.plot(sol.t, sol.y.T)
plt.xlabel('Time')
plt.ylabel('y')
plt.legend(['y1', 'y2'])
plt.title('Solution of the system of differential equations')
plt.grid(True)
plt.show()

