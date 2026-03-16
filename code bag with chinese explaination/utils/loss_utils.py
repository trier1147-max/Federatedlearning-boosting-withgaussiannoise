import torch  # 导入PyTorch库
import torch.nn.functional as F  # 导入PyTorch的功能模块

# 定义Softmax激活函数，设置dim=1表示对每一行进行softmax操作
_softmax = torch.nn.Softmax(dim=1)

# 定义Focal Loss函数，用于处理不平衡的分类问题
def focal_loss(f_data, label, gamma=2, num_classes=10):
    # 计算预测的概率分布
    p = _softmax(f_data)
    
    # 将标签转换为one-hot编码
    label = F.one_hot(label, num_classes=num_classes)
    
    # 计算模型预测的正确类的概率
    p_c = torch.sum(p * label, dim=1)
    
    # 计算Focal Loss
    return torch.mean( - (1 - p_c) ** gamma * p_c.log())

# 定义Dx Cross Entropy函数，计算交叉熵损失的梯度
def Dx_cross_entropy(input, target):
    input.requires_grad = True  # 设置输入张量需要计算梯度
    loss = torch.nn.functional.cross_entropy(input, target, reduction='sum')  # 计算交叉熵损失
    grad = torch.autograd.grad(loss, input)[0]  # 计算损失相对于输入的梯度
    return grad
