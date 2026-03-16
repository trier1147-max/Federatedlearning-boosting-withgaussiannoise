import torch  # 导入PyTorch库，用于深度学习的张量操作
import torch.nn as nn  # 导入PyTorch的神经网络模块
import torch.nn.functional as F  # 导入PyTorch的函数式API，用于定义激活函数等操作

# 定义多层感知机（MLP）模型类，继承自nn.Module
class MLP(nn.Module):
    def __init__(self, n_class, hidden_size=(128, 128), device='cuda'):
        super(MLP, self).__init__()  # 调用父类的构造函数进行初始化
        self.device = device  # 设置模型的设备（CPU或GPU）
        self.n_class = n_class  # 设置分类的类别数量
        
        # 定义第一层全连接层，输入大小为28x28（MNIST图像大小），输出大小为hidden_size[0]
        self.fc1 = nn.Linear(28 * 28, hidden_size[0])
        # nn.init.normal_(self.fc1.weight.data, 0.0, 1 / self.width / self.height / self.n_channel)  # 初始化权重（已注释）
        
        # 定义第二层全连接层，输入大小为hidden_size[0]，输出大小为hidden_size[1]
        self.fc2 = nn.Linear(hidden_size[0], hidden_size[1])
        # nn.init.normal_(self.fc2.weight.data, 0.0, 1 / hidden_size[0])  # 初始化权重（已注释）
        
        # 定义第三层全连接层，输入大小为hidden_size[1]，输出大小为n_class（类别数）
        self.fc3 = nn.Linear(hidden_size[1], n_class)
        # nn.init.normal_(self.fc3.weight.data, 0.0, 1 / hidden_size[1])  # 初始化权重（已注释）

        # dropout layer (p=0.2)
        # dropout prevents overfitting of data
        # self.dropout = nn.Dropout(0.2)  # 定义Dropout层用于防止过拟合（已注释）
        
        self.activation = F.leaky_relu  # 设置激活函数为Leaky ReLU

        self.to(self.device)  # 将模型移动到指定设备（如GPU）
        self.requires_grad_(False)  # 禁用所有参数的梯度计算
        # self.apply(weights_init)  # 初始化权重的函数（已注释）

    # 定义前向传播函数，接收输入x，返回输出
    def forward(self, x):
        # flatten image input
        x = torch.flatten(x, start_dim=1)  # 将输入的图像展平成一维向量
        
        # add hidden layer, with relu activation function
        x = self.activation(self.fc1(x))  # 应用第一层全连接层和激活函数
        x = self.activation(self.fc2(x))  # 应用第二层全连接层和激活函数
        x = self.fc3(x)  # 应用第三层全连接层
        return x  # 返回输出
