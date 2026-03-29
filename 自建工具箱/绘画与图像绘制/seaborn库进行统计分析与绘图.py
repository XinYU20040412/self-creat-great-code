# -*- coding: utf-8 -*-
"""
Created on Sun Aug  4 15:50:14 2024

@author: ASUS
"""
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
'''
#热图
import seaborn as sns
import matplotlib.pyplot as plt

# 生成数据示例（二维矩阵）
data = [[0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9]]

# 绘制热图
sns.heatmap(data, annot=True, cmap='YlGnBu', linewidths=.5)
plt.show()
'''
"""
#散点图
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
sns.set()
# 生成数据示例
np.random.seed(0)
x = np.random.randn(100)
y = 2 * x + np.random.randn(100)

# 绘制散点图
sns.scatterplot(x=x, y=y)
plt.show()
"""


"""
#多元关系图
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
# 生成数据示例
np.random.seed(0)
data = pd.DataFrame(np.random.randn(100, 4), columns=['A', 'B', 'C', 'D'])

# 绘制 Pairplot
sns.pairplot(data)
plt.show()
"""
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 生成数据示例（二维矩阵）
np.random.seed(0)
data = np.random.rand(10, 12)

# 绘制 Clustermap
sns.clustermap(data)
plt.show()
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# 生成数据示例
np.random.seed(0)
data = pd.DataFrame(np.random.randn(100, 2), columns=['X', 'Y'])

# 绘制 Jointplot
sns.jointplot(x='X', y='Y', data=data, kind='scatter')
plt.show()

