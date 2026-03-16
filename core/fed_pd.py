import torch  # 导入PyTorch库，用于深度学习中的张量操作
import torch.nn.functional as F  # 导入PyTorch中的函数式API，用于定义损失函数等操作
import copy  # 导入copy模块，用于深拷贝Python对象
from api import FedAlgorithm  # 从api模块中导入联邦算法基类FedAlgorithm
from utils.general_utils import weighted_sum_functions  # 导入通用工具函数，用于模型加权求和
from collections import namedtuple  # 导入namedtuple，用于创建简单的不可变类
from typing import List  # 导入List，用于类型注解
import ray  # 导入Ray库，用于分布式计算

# 定义服务器和客户端状态的数据结构，使用namedtuple
FEDPD_server_state = namedtuple("FEDPD_server_state", ['global_round', 'model'])  # 服务器状态包含全局轮次和模型
FEDPD_client_state = namedtuple("FEDPD_client_state", ['global_round', 'model', 'lambda_var', 'model_delta'])  # 客户端状态包含全局轮次、模型、拉格朗日乘子和模型增量

# 定义联邦PD算法类，继承自FedAlgorithm
class FEDPD(FedAlgorithm):
    def __init__(self, init_model, client_dataloaders, loss, loggers, config, device):
        # 调用父类的构造函数进行初始化
        super(FEDPD, self).__init__(init_model, client_dataloaders, loss, loggers, config, device)
        self.eta = config.eta  # 学习率参数
        self.n_workers = config.n_workers  # 总的客户端数量
        self.n_workers_per_round = config.n_workers_per_round  # 每轮参与训练的客户端数量
        if self.config.use_ray:
            ray.init()  # 如果配置中启用了Ray，则初始化Ray

    # 服务器初始化函数，初始化服务器状态
    def server_init(self, init_model):
        return FEDPD_server_state(global_round=0, model=init_model)

    # 客户端初始化函数，初始化客户端状态
    def client_init(self, server_state: FEDPD_server_state, client_dataloader):
        return FEDPD_client_state(global_round=server_state.global_round, model=server_state.model, lambda_var=None, model_delta=None)

    # 客户端执行步骤函数，对活跃的客户端进行本地训练
    def clients_step(self, clients_state, weights, active_ids):
        # 选出活跃的客户端及其对应的数据加载器和权重
        active_clients = zip([clients_state[i] for i in active_ids],
                             [self.client_dataloaders[i] for i in active_ids],
                             [weights[i] for i in active_ids])
        # 如果未使用Ray，则在本地逐个对客户端进行训练
        if not self.config.use_ray:
            new_clients_state = [
                client_step(self.config, weight, self.loss, self.device, client_state, client_dataloader, self.eta)
                for client_state, client_dataloader, weight in active_clients]
        else:
            # 如果使用了Ray，则进行分布式训练
            new_clients_state = ray.get(
                [ray_dispatch.remote(self.config, weight, self.loss, self.device, client_state, client_dataloader, self.eta)
                 for client_state, client_dataloader, weight in active_clients])
        # 更新每个客户端的状态
        for i, new_client_state in zip(active_ids, new_clients_state):
            clients_state[i] = new_client_state
        return clients_state

    # 服务器执行步骤函数，聚合客户端模型更新
    def server_step(self, server_state: FEDPD_server_state, client_states: FEDPD_client_state, weights, active_ids):
        # 选出活跃的客户端状态
        active_clients = [client_states[i] for i in active_ids]

        # 使用加权求和函数更新服务器模型
        new_model = weighted_sum_functions([client_state.model_delta for client_state in active_clients] +
                                           [server_state.model],
                                           [self.config.global_lr / len(active_ids) for i in active_ids] +
                                           [1.])

        # 创建新的服务器状态，更新全局轮次和模型
        new_server_state = FEDPD_server_state(
            global_round=server_state.global_round + 1,
            model=new_model
        )
        return new_server_state

    # 客户端更新函数，用于更新客户端状态
    def clients_update(self, server_state: FEDPD_server_state, clients_state: List[FEDPD_client_state], active_ids):
        return [FEDPD_client_state(global_round=server_state.global_round, model=server_state.model, lambda_var=client.lambda_var, model_delta=None)
                for client in clients_state]

# 客户端训练步骤函数，在本地数据集上训练模型
def client_step(config, weight, loss_fn, device, client_state: FEDPD_client_state, client_dataloader, eta):
    f_local = copy.deepcopy(client_state.model)  # 深拷贝客户端模型，创建本地模型
    f_initial = client_state.model  # 保存初始模型状态
    f_local.requires_grad_(True)  # 允许计算梯度

    optimizer = torch.optim.SGD(f_local.parameters(), lr=config.local_lr, weight_decay=config.weight_decay)  # 初始化优化器

    # 本地训练循环
    for epoch in range(config.local_epoch):
        for data, label in client_dataloader:
            optimizer.zero_grad()  # 梯度归零
            data = data.to(device)
            label = label.to(device)
            loss = loss_fn(f_local(data), label) * weight  # 计算加权损失

            # 如果存在拉格朗日乘子变量，计算线性惩罚项
            if client_state.lambda_var is not None:
                linear_penalty = 0.
                for param_1, param_2 in zip(f_local.parameters(), client_state.lambda_var):
                    linear_penalty += torch.sum(param_1 * param_2)
                loss += linear_penalty

            # 计算二次惩罚项
            quad_penalty = 0.0
            for theta, theta_init in zip(f_local.parameters(), f_initial.parameters()):
                quad_penalty += F.mse_loss(theta, theta_init, reduction='sum')

            loss += quad_penalty / 2. / eta  # 总损失包括二次惩罚项

            loss.backward()  # 反向传播计算梯度
            torch.nn.utils.clip_grad_norm_(parameters=f_local.parameters(), max_norm=config.gradient_clip_constant)  # 梯度裁剪

            optimizer.step()  # 更新模型参数

    # 更新对偶变量
    with torch.autograd.no_grad():
        lambda_delta = tuple(
            (param_1 - param_2) / eta * config.fed_pd_dual_lr for param_1, param_2 in zip(f_local.parameters(), f_initial.parameters()))

        if client_state.lambda_var is None:
            lambda_var = lambda_delta  # 如果对偶变量为空，则直接赋值
        else:
            lambda_var = tuple((param_1 + param_2) for param_1, param_2 in zip(client_state.lambda_var, lambda_delta))  # 否则累加对偶变量

        # 计算模型增量，存储在f_local中
        sd = f_local.state_dict()
        for key, param in zip(sd, lambda_var):
            sd[key] = eta * param
        f_local.load_state_dict(sd)

    # 返回更新后的客户端状态
    return FEDPD_client_state(global_round=client_state.global_round, model=None, lambda_var=lambda_var, model_delta=f_local)

# Ray远程函数，用于并行化客户端训练步骤
@ray.remote(num_gpus=.25)
def ray_dispatch(config, weight, loss_fn, device, client_state: FEDPD_client_state, client_dataloader, eta):
    return client_step(config, weight, loss_fn, device, client_state, client_dataloader, eta)
