from model import convnet, mlp, resnet  # 导入自定义的模型模块
import torch.nn as nn  # 导入PyTorch的神经网络模块
import torch  # 导入PyTorch库

# 定义一个函数用于创建模型
def make_model(args, n_classes, n_channels, device, img_size=32):
    # 将字符串格式的隐藏层尺寸转换为整数元组
    dense_hidden_size = tuple([int(a) for a in args.dense_hid_dims.split("-")])
    conv_hidden_size = tuple([int(a) for a in args.conv_hid_dims.split("-")])

    # 根据指定的模型类型创建相应的模型
    if args.model == "convnet":
        model = convnet.LeNet5(n_classes, n_channels, img_size, conv_hidden_size, dense_hidden_size, device)  # 创建卷积神经网络模型
    elif args.model == "mlp":
        model = mlp.MLP(n_classes, dense_hidden_size, device)  # 创建多层感知器模型
    elif args.model == "resnet":
        model = resnet.resnet20().to(device)  # 创建ResNet模型并将其移动到指定设备
    else:
        raise NotImplementedError  # 如果模型类型未实现，则抛出异常

    return model  # 返回创建的模型

# 定义一个函数集合类，用于表示多个函数的集合及其加权和
class FunctionEnsemble(nn.Module):
    def __init__(self):
        super(FunctionEnsemble, self).__init__()
        self.function_list = []  # 存储函数的列表
        self.weight_list = []  # 存储函数对应的权重的列表

    def forward(self, x):
        if len(self.function_list) != len(self.weight_list):
            raise RuntimeError  # 如果函数列表和权重列表的长度不一致，抛出异常
        if len(self.function_list) == 0:
            return 0.  # 如果没有函数，则返回0
        # 计算加权和
        y = torch.sum(
                torch.stack(
                    [weight * function(x)
                     for function, weight in zip(self.function_list, self.weight_list)]  # 对每个函数计算其加权输出
                ),
                dim=0  # 对所有函数的加权输出进行求和
            )

        return y  # 返回加权和

    # 添加一个函数及其对应的权重到集合中
    def add_function(self, f, weight):
        self.function_list.append(f)
        self.weight_list.append(weight)

    # 将另一个函数集合的函数和权重添加到当前集合中
    def add_ensemble(self, ensemble):
        self.function_list = self.function_list + ensemble.function_list
        self.weight_list = self.weight_list + ensemble.weight_list

    # 按因子重新缩放权重
    def rescale_weights(self, factor):
        self.weight_list = [weight * factor for weight in self.weight_list]

# 定义一个残差类，用于计算函数梯度和弱学习器之间的残差
class Residual(nn.Module):
    def __init__(self):
        super(Residual, self).__init__()
        self.func_grads = []  # 存储函数梯度的列表
        self.weak_learners = []  # 存储弱学习器的列表

    def forward(self, x, y):
        if len(self.func_grads) != len(self.weak_learners):
            raise RuntimeError  # 如果函数梯度和弱学习器的数量不一致，抛出异常
        if len(self.func_grads) == 0:
            return 0.  # 如果没有函数梯度和弱学习器，则返回0
        # 计算残差
        y = torch.sum(
                torch.stack(
                    [func_grad(x, y) - weak_learner(x)
                     for func_grad, weak_learner in zip(self.func_grads, self.weak_learners)]  # 对每个函数梯度和弱学习器计算其残差
                ),
                dim=0  # 对所有残差进行求和
            )

        return y  # 返回残差

    # 添加一个函数梯度和对应的弱学习器到列表中
    def add(self, func_grad, weak_learner):
        self.func_grads.append(func_grad)
        self.weak_learners.append(weak_learner)
