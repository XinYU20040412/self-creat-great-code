# -*- coding: utf-8 -*-
from matplotlib import pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D


def draw_3D_funs(X,Y,fun):
    # X为一列表[起始坐标, 终止坐标, 步长]
    # Y为一列表[起始坐标, 终止坐标, 步长]
    # 作为绘制3D图形的XOY平面
    # fun为一个有两个参数的函数
    # 展示绘制的图形
    figure = plt.figure()
    ax = Axes3D(figure)  # 设置图像为三维格式
    X = np.arange(X[0], X[1], X[2])
    Y = np.arange(Y[0], Y[1], Y[2])  # X,Y的范围
    X,Y = np.meshgrid(X,Y)  # 绘制网格
    Z = fun(X, Y)
    ax.plot_surface(X,Y,Z,rstride=1,cstride=1,cmap='rainbow')  # 绘制3D图，后面的参数为调节图像的格式
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.show()  # 展示图片

def fitness1(X,Y):
    r = np.sqrt((X-50)**2+(Y-50)**2)+np.e
    Z = -(np.sin(r)/r+1)
    return Z
# def fitness2(X,Y):
#     Z = (Y-51*(X**2)/(40*np.pi**2)+5*X/np.pi-6)**2 + 10*(1-1/(8*np.pi))*np.cos(X)+10
#     return Z
# def fitness3(X,Y): # 可扩展到高维
#     Z = (X**2/4000+Y**2/4000)-np.cos(X)*np.cos(Y/np.sqrt(2))+1
#     return Z
# def fitness4(X,Y):
#    Z = -np.cos(X) * np.cos(Y) * np.exp(-((X-np.pi)**2 + (Y-np.pi)**2))
#    return Z
def fitness5(X,Y):  # 可扩展到高维
    Z = -X*np.sin(np.sqrt(np.abs(X)))-Y*np.sin(np.sqrt(np.abs(Y)))
    return Z
   


draw_3D_funs([0,100,0.5], [0,100,0.5], fitness1)
# draw_3D_funs([-5,10,0.1], [0,15,0.1], fitness2)
# draw_3D_funs([-20,20,0.1], [-20,20,0.1], fitness3)
# draw_3D_funs([-20,20,0.1], [-20,20,0.1], fitness4)
# draw_3D_funs([-500,500,1], [-500,500,1], fitness5)