# 测试函数整合

用于统一可视化和对比常见优化测试函数。

## 文件说明
- [drawfuns.py](drawfuns.py)：3D 曲面绘制入口。
- [单目标优化测试函数(维基百科).png](单目标优化测试函数(维基百科).png)：函数速查图。
- [几个经典测试函数PDF版本.pdf](几个经典测试函数PDF版本.pdf)：函数资料。

## 常见函数与意义
- Sphere：凸函数，检查算法基础收敛。
- Rastrigin：高频多峰，测试跳出局部极值能力。
- Ackley：平坦区+中心陷阱，测试全局探索与局部收敛平衡。
- Eggholder/Schaffer 等：强非凸复杂地形。

## 使用方式
```bash
python drawfuns.py
```

建议先用这些函数比较不同算法（PSO/DE/CMA-ES）的收敛速度与稳定性。
