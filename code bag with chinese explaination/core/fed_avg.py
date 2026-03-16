import torch  # 导入PyTorch库，用于深度学习的张量操作
import torch.optim as optim  # 导入PyTorch的优化器模块，用于模型训练
import copy  # 导入copy模块，用于深拷贝对象
from api import FedAlgorithm  # 从api模块导入联邦算法的基类FedAlgorithm
from utils.general_utils import weighted_sum_functions, compute_model_delta  # 导入通用工具函数，用于计算模型更新
from collections import namedtuple  # 导入namedtuple，用于创建简单的不可变类
from typing import List  # 导入List，用于类型注解
import ray  # 导入Ray库，用于分布式计算

# 定义服务器和客户端状态的数据结构，使用namedtuple
FEDAVG_server_state = namedtuple("FEDAVG_server_state", ['global_round', 'model'])
FEDAVG_client_state = namedtuple("FEDAVG_client_state", ['global_round', 'model', 'model_delta'])

# 定义联邦平均算法类，继承自FedAlgorithm
class FEDAVG(FedAlgorithm):
    def __init__(self, init_model, client_dataloaders, loss, loggers, config, device):
        # 调用父类的构造函数进行初始化
        super(FEDAVG, self).__init__(init_model, client_dataloaders, loss, loggers, config, device)
        # 如果配置中启用了Ray，则初始化Ray
        if self.config.use_ray:
            ray.init(log_to_driver=False)

    # 服务器初始化函数，初始化服务器状态
    def server_init(self, init_model):
        return FEDAVG_server_state(global_round=0, model=init_model)

    # 客户端初始化函数，初始化客户端状态
    def client_init(self, server_state: FEDAVG_server_state, client_dataloader):
        return FEDAVG_client_state(global_round=server_state.global_round, model=server_state.model, model_delta=None)

    # 客户端执行步骤函数，对活跃的客户端进行本地训练
    def clients_step(self, clients_state, weights, active_ids):
        # 选出活跃的客户端及其对应的数据加载器
        active_clients = zip([clients_state[i] for i in active_ids], [self.client_dataloaders[i] for i in active_ids])
        # 如果未使用Ray，则在本地逐个对客户端进行训练
        if not self.config.use_ray:
            new_clients_state = [client_step(self.config, self.loss, self.device, client_state, client_dataloader)
                    for client_state, client_dataloader in active_clients]
        else:
            # 如果使用了Ray，则进行分布式训练
            new_clients_state = ray.get([ray_dispatch.remote(self.config, self.loss, self.device, client_state, client_dataloader)
                            for client_state, client_dataloader in active_clients])
        # 更新每个客户端的状态
        for i, new_client_state in zip(active_ids, new_clients_state):
            clients_state[i] = new_client_state
        return clients_state

    # 服务器执行步骤函数，聚合客户端模型更新
    def server_step(self, server_state: FEDAVG_server_state, client_states: List[FEDAVG_client_state], weights, active_ids):
        # 选出活跃的客户端状态
        active_clients = [client_states[i] for i in active_ids]
        # 使用加权求和函数更新服务器模型
        new_model = weighted_sum_functions([client_state.model_delta for client_state in active_clients] +
                                           [server_state.model],
                                           [weights[i] * self.config.global_lr / len(active_ids) for i in active_ids] +
                                           [1.])
        # 创建新的服务器状态，更新全局轮次和模型
        new_server_state = FEDAVG_server_state(
            global_round=server_state.global_round + 1,
            model=new_model
        )
        return new_server_state

    # 客户端更新函数，用于更新客户端状态
    def clients_update(self, server_state: FEDAVG_server_state, clients_state: List[FEDAVG_client_state], active_ids):
        return [FEDAVG_client_state(global_round=server_state.global_round, model=server_state.model, model_delta=None) for _ in clients_state]

# Ray远程函数，用于并行化客户端训练步骤
@ray.remote(num_gpus=.25)
def ray_dispatch(config, loss_fn, device, client_state: FEDAVG_client_state, client_dataloader):
    return client_step(config, loss_fn, device, client_state, client_dataloader)

# 客户端训练步骤函数，在本地数据集上训练模型
def client_step(config, loss_fn, device, client_state: FEDAVG_client_state, client_dataloader):
    f_local = copy.deepcopy(client_state.model)  # 深拷贝客户端模型
    f_local.requires_grad_(True)  # 允许计算梯度
    lr_decay = 1.  # 学习率衰减系数

    # 初始化优化器
    optimizer = optim.SGD(f_local.parameters(), lr=lr_decay*config.local_lr, weight_decay=config.weight_decay)

    # 本地训练循环
    for epoch in range(config.local_epoch):
        for data, label in client_dataloader:
            optimizer.zero_grad()  # 梯度归零
            data = data.to(device)
            label = label.to(device)
            loss = loss_fn(f_local(data), label)  # 计算损失
            if config.l2_reg > 0:
                # 添加L2正则化项
                l2_norm = torch.norm(torch.stack([torch.norm(param) for param in f_local.parameters()]))
                loss += .5 * config.l2_reg * l2_norm ** 2
            loss.backward()  # 反向传播计算梯度
            if config.use_gradient_clip:
                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(parameters=f_local.parameters(),
                                               max_norm=config.gradient_clip_constant)

            optimizer.step()  # 更新模型参数

    # 计算模型更新量（模型差异）
    model_delta = compute_model_delta(f_local, client_state.model)

    # 返回更新后的客户端状态
    return FEDAVG_client_state(global_round=client_state.global_round, model=None, model_delta=model_delta)

# 裁剪模型更新量（模型差异）函数
def clip_model_delta(model_delta, threshold=1.):
    sd = model_delta.state_dict()  # 获取模型状态字典
    total_norm = torch.norm(torch.stack([torch.norm(sd[key]) for key in sd])).item()  # 计算模型更新的总范数
    clip_coef = threshold / (total_norm + 1e-6)  # 计算裁剪系数
    if clip_coef < 1:
        for key in sd:
            sd[key].mul_(clip_coef)  # 如果需要，则裁剪模型更新
    model_delta.load_state_dict(sd)  # 重新加载裁剪后的状态字典到模型中
    return model_delta
