import matplotlib.pyplot as plt
import pandas as pd
import matplotlib.font_manager as fm

# 创建数据集 A
data_a = {
    'ID': ['u1', 'u2', 'u3'],
    'x1': ['', '', ''],
    'x2': ['', '', ''],
    'x3': ['', '', ''],
    'Y1': ['', '', '']
}
df_a = pd.DataFrame(data_a)

# 创建数据集 B
data_b = {
    'ID': ['u4', 'u5', 'u6'],
    'x1': ['', '', ''],
    'x2': ['', '', ''],
    'x3': ['', '', ''],
    'Y1': ['', '', '']
}
df_b = pd.DataFrame(data_b)

# 设置中文字体
font_path = "C:/Windows/Fonts/simsun.ttc"  # 适用于 Windows 系统，Linux 或 Mac 可能需要调整路径
prop = fm.FontProperties(fname=font_path)

# 绘制数据集 A 和数据集 B
fig, ax = plt.subplots(1, 2, figsize=(10, 4))

# 绘制数据集 A
ax[0].axis('off')
table_a = ax[0].table(cellText=df_a.values, colLabels=df_a.columns, loc='center', cellLoc='center', colColours=['#f0f0f0']*5)
ax[0].set_title("数据集 A", fontsize=14, fontproperties=prop, pad=-4)

# 绘制数据集 B
ax[1].axis('off')
table_b = ax[1].table(cellText=df_b.values, colLabels=df_b.columns, loc='center', cellLoc='center', colColours=['#f0f0f0']*5)
ax[1].set_title("数据集 B", fontsize=14, fontproperties=prop, pad=-4)

# 调整布局
plt.subplots_adjust(wspace=0.5)
plt.tight_layout()
plt.show()
