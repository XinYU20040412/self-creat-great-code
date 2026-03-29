# 优化算法

本目录是仓库核心，覆盖从经典启发式到现代演化优化的主流路径。

## 目录职责

### 基础与经典
- [1_randomwalk1.py](1_randomwalk1.py)
- [1_randomwalk2.py](1_randomwalk2.py)
- [2_pso.py](2_pso.py)
- [2_pso_tsp.py](2_pso_tsp.py)
- [4_蚁群算法.py](4_蚁群算法.py)
- [4_退火SA.ipynb](4_退火SA.ipynb)

### 多目标与混合
- [3_NSGA多目标遗传算法.py](3_NSGA多目标遗传算法.py)
- [3_动态剪枝aesaga.py](3_动态剪枝aesaga.py)
- [5_aesaga+牛顿法.ipynb](5_aesaga+牛顿法.ipynb)
- [5-差分法+L-BFGS.ipynb](5-差分法+L-BFGS.ipynb)

### 新增强化实现（本次补充）
- [6_cma_es.py](6_cma_es.py)：CMA-ES（强黑盒连续优化）
- [7_nsga2.py](7_nsga2.py)：工程化 NSGA-II（SBX + 多项式变异）
- [8_de_lbfgsb_hybrid.py](8_de_lbfgsb_hybrid.py)：DE 全局 + L-BFGS-B 局部

### 辅助
- [测试函数整合](测试函数整合/README.md)
- [4_Wavefront 算法.py](4_Wavefront%20算法.py)

## 算法脉络与边界

### 1) 单目标连续优化
- PSO/SA/ACO：好上手，工程直觉强。
- DE：鲁棒全局搜索能力更强。
- CMA-ES：在复杂黑盒上通常更稳定。
- DE+L-BFGS-B：全局+局部精修，适合追求高精度。

### 2) 多目标优化
- NSGA-II 是工业界常用基线。
- 关键在于：非支配排序 + 拥挤距离 + 多样性维护。

### 3) 能力边界
- 启发式优化通常**不保证全局最优证明**。
- 维度越高、评价越贵，参数和预算越关键。
- 建议结合多次随机种子统计结果。

## 快速运行（新增脚本）
```bash
python 6_cma_es.py --func rastrigin --dim 10 --iters 200
python 7_nsga2.py --generations 180 --pop 100
python 8_de_lbfgsb_hybrid.py --func ackley --dim 10 --gens 200
```

## 给初学者的建议
1. 先跑 [6_cma_es.py](6_cma_es.py) 看收敛曲线。
2. 再跑 [7_nsga2.py](7_nsga2.py) 看 Pareto 前沿。
3. 最后跑 [8_de_lbfgsb_hybrid.py](8_de_lbfgsb_hybrid.py) 理解“全局+局部”的工程套路。
