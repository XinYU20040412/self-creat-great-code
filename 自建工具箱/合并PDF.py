# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 23:25:53 2024

@author: ASUS
"""


from PyPDF2 import PdfMerger

# 创建 PdfMerger 对象
merger = PdfMerger()

# 添加需要合并的 PDF 文件
pdf_files = ['file1.pdf', 'file2.pdf', 'file3.pdf']

for pdf in pdf_files:
    merger.append(pdf)


# 输出合并后的 PDF 文件
merger.write("merged_output.pdf")
merger.close()
#%%
import pikepdf

# 创建一个新的 PDF 文件
with pikepdf.Pdf.new() as pdf_output:
    # 添加每个 PDF 文件的页面
    pdf_files = ['file1.pdf', 'file2.pdf', 'file3.pdf']
    for pdf_file in pdf_files:
        with pikepdf.open(pdf_file) as pdf_input:
            pdf_output.pages.extend(pdf_input.pages)

    # 保存合并后的文件
    pdf_output.save("merged_output.pdf")
