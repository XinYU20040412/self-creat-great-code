# -*- coding: utf-8 -*-
"""
Created on Sun Aug  4 16:05:04 2024

@author: ASUS
"""

from PIL import Image

# 1. 定义输入图片路径和输出EPS文件路径
input_image_path = r"C:\Users\ASUS\Desktop\fig.444.png"# 修改为你的输入图片路径
output_eps_path = r"C:\Users\ASUS\Desktop\fig444.eps"  # 修改为你的桌面上输出的EPS文件路径

# 2. 打开图片文件
img = Image.open(input_image_path)

# 3. 将图片转换为RGB模式（如果不是的话）
if img.mode != 'RGB':
    img = img.convert('RGB')

# 4. 将图片保存为EPS格式
img.save(output_eps_path, format='EPS')

# 5. 提示保存成功
print(f"图片已成功转换并保存为EPS格式到 {output_eps_path}")
