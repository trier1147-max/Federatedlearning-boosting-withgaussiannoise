import torch.nn as nn  # 导入PyTorch的神经网络模块
import torch.nn.functional as F  # 导入PyTorch的函数式API，用于定义激活函数等操作
import torch  # 导入PyTorch库

# 定义LeNet5神经网络模型类，继承自nn.Module
class LeNet5(nn.Module):
    def __init__(self, n_class=10, n_channels=3, img_size=32, conv_size=(6, 16),
                 hidden_size=(120, 84), device='cuda'):
        super(LeNet5, self).__init__()  # 调用父类的构造函数进行初始化
        self.device = device  # 设置模型的设备（CPU或GPU）
        
        # 根据输入图像大小设置卷积核宽度
        if img_size == 32:
            width = 5  # 如果输入图像大小为32x32，则宽度设置为5
        elif img_size == 28:
            width = 4  # 如果输入图像大小为28x28，则宽度设置为4
        else:
            raise NotImplementedError  # 如果图像大小不为32或28，抛出未实现错误
        
        self.activation = F.leaky_relu  # 设置激活函数为Leaky ReLU
        
        # 定义第一层卷积层，输入通道数为n_channels，输出通道数为conv_size[0]，卷积核大小为5x5
        self.conv1 = nn.Conv2d(n_channels, conv_size[0], 5)
        
        # 定义最大池化层，池化窗口大小为2x2
        self.pool = nn.MaxPool2d(2, 2)
        
        # 定义第二层卷积层，输入通道数为conv_size[0]，输出通道数为conv_size[1]，卷积核大小为5x5
        self.conv2 = nn.Conv2d(conv_size[0], conv_size[1], 5)
        
        # 定义第一层全连接层，输入大小为conv_size[1] * width * width，输出大小为hidden_size[0]
        self.fc1 = nn.Linear(conv_size[1] * width * width, hidden_size[0])
        
        # 定义第二层全连接层，输入大小为hidden_size[0]，输出大小为hidden_size[1]
        self.fc2 = nn.Linear(hidden_size[0], hidden_size[1])
        
        # 定义第三层全连接层，输入大小为hidden_size[1]，输出大小为n_class（类别数）
        self.fc3 = nn.Linear(hidden_size[1], n_class)

        self.requires_grad_(False)  # 禁用所有参数的梯度计算
        self.to(device)  # 将模型移动到指定设备（如GPU）

        # 默认情况下，使用Kaiming Uniform方法初始化层的权重
        # self.apply(weight_init)  # 注释掉的初始化代码

    # 定义前向传播函数，接收输入x，返回输出
    def forward(self, x, debug=False):
        if debug:  # 如果启用调试模式
            x = self.pool(self.activation(self.conv1(x)))  # 应用第一层卷积、激活函数和池化
            print("1", torch.isnan(x).any())  # 检查结果是否有NaN值
            x = self.pool(self.activation(self.conv2(x)))  # 应用第二层卷积、激活函数和池化
            print("2", torch.isnan(x).any())
            x = x.view(x.shape[0], -1)  # 展平成一维向量
            x = self.activation(self.fc1(x))  # 应用第一层全连接层和激活函数
            print("3", torch.isnan(x).any())
            x = self.activation(self.fc2(x))  # 应用第二层全连接层和激活函数
            print("4", torch.isnan(x).any())
            x = self.fc3(x)  # 应用第三层全连接层
            print("5", torch.isnan(x).any())
        else:  # 正常模式
            x = self.pool(self.activation(self.conv1(x)))  # 应用第一层卷积、激活函数和池化
            x = self.pool(self.activation(self.conv2(x)))  # 应用第二层卷积、激活函数和池化
            x = x.view(x.shape[0], -1)  # 展平成一维向量
            x = self.activation(self.fc1(x))  # 应用第一层全连接层和激活函数
            x = self.activation(self.fc2(x))  # 应用第二层全连接层和激活函数
            x = self.fc3(x)  # 应用第三层全连接层
        return x  # 返回输出

# 初始化权重的函数（未使用，注释掉了）
# def weight_init(m):
#     if isinstance(m, nn.Conv2d):
#         nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain('leaky_relu'))  # Xavier初始化
#         nn.init.zeros_(m.bias)  # 偏置初始化为零
#     elif isinstance(m, nn.Linear):
#         nn.init.xavier_normal_(m.weight)  # Xavier初始化
#         nn.init.zeros_(m.bias)  # 偏置初始化为零
