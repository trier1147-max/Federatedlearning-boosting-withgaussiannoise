from api import PrimalDualFedAlgorithm, FedAlgorithm  # 从api模块导入PrimalDualFedAlgorithm和FedAlgorithm类
from tqdm import trange  # 导入trange函数，用于进度条显示
from collections import namedtuple  # 导入namedtuple，用于创建简单的不可变类
import torch  # 导入PyTorch库，用于深度学习的张量操作

# 定义服务器状态的数据结构，使用namedtuple
RLFL_server_state = namedtuple("ImFL_server_state", ['global_round', 'model'])  # 服务器状态包含全局轮次和模型

# 定义比率损失联邦学习算法类，继承自PrimalDualFedAlgorithm
class RatioLossFL(PrimalDualFedAlgorithm):
    def __init__(self, fed_algorithm: FedAlgorithm, config, logger, auxiliary_data):
        # 调用父类的构造函数进行初始化
        super(RatioLossFL, self).__init__(fed_algorithm, config, logger, auxiliary_data)
        self.alpha = 1.  # 初始化alpha参数，用于计算损失权重
        self.beta = .1  # 初始化beta参数，用于计算损失权重

    # 服务器初始化函数，初始化服务器状态
    def server_init(self) -> RLFL_server_state:
        model = self.primal_fed_algorithm.server_state.model  # 获取初始模型
        return RLFL_server_state(global_round=0, model=model)

    # 联邦学习步骤函数，执行一轮全局和局部更新
    def step(self):
        Ra_p = compute_Ra_p(self.server_state.model, self.auxiliary_data)  # 计算每个类的比例损失
        loss_weights = self.alpha + self.beta * Ra_p  # 根据Ra_p计算损失权重
        self.primal_fed_algorithm.loss = torch.nn.CrossEntropyLoss(weight=loss_weights)  # 设置联邦算法的损失函数，使用带权重的交叉熵损失
        self.primal_fed_algorithm.fit([1.] * self.config.n_workers, self.config.n_p_steps)  # 训练模型，使用均等权重的客户端
        # 更新服务器状态，增加全局轮次并更新模型
        self.server_state = RLFL_server_state(self.server_state.global_round+1, self.primal_fed_algorithm.server_state.model)

# 计算每个类的比例损失函数
def compute_Ra_p(model, data_label):
    # data_label 应该是一个列表，列表的第i个元素应该是元组（数据，标签），用于表示第i类的数据
    model.requires_grad_(True)  # 允许计算梯度
    n_classes = len(data_label)  # 获取类别的数量
    loss_fn = torch.nn.CrossEntropyLoss()  # 使用交叉熵损失函数
    Delta_W = []  # 存储每个类别的梯度

    # 对每个类别计算梯度
    for c in range(n_classes):
        data, label = data_label[c]  # 获取第c类的数据和标签
        data, label = data.to(model.device), label.to(model.device)  # 将数据和标签移动到模型的设备上
        f_data = model(data)  # 计算模型输出
        loss = loss_fn(f_data, label)  # 计算损失
        grad_c = torch.autograd.grad(loss, model.parameters())  # 计算损失相对于模型参数的梯度
        Delta_W.append(grad_c[-2])  # 将梯度添加到Delta_W列表中

    # 计算每个类的比例损失
    Delta_W_sum = torch.sum(torch.stack(Delta_W, dim=0), dim=0)  # 计算所有类别梯度的和
    Ra_p = [torch.abs(torch.mean(
                (n_classes-1)*Delta_W[p] / (Delta_W_sum - Delta_W[p]),  # 计算比率损失
                dim=1)[p]) for p in range(n_classes)]
    Ra_p = torch.stack(Ra_p)  # 将结果堆叠为张量

    model.requires_grad_(False)  # 禁用梯度计算
    return Ra_p  # 返回每个类的比例损失
