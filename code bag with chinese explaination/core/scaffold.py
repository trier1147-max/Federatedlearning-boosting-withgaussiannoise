import torch  # 导入PyTorch库，用于深度学习的张量操作
import copy  # 导入copy模块，用于深拷贝Python对象
from api import FedAlgorithm  # 从api模块导入联邦算法基类FedAlgorithm
from utils.general_utils import weighted_sum_functions, compute_model_delta  # 导入通用工具函数，用于模型加权求和和计算模型增量
from collections import namedtuple  # 导入namedtuple，用于创建简单的不可变类
from typing import List  # 导入List，用于类型注解
import ray  # 导入Ray库，用于分布式计算

# 定义服务器和客户端状态的数据结构，使用namedtuple
SCAFFOLD_server_state = namedtuple("SCAFFOLD_server_state", ['global_round', 'model', 'c'])  # 服务器状态包含全局轮次、模型和辅助变量c
SCAFFOLD_client_state = namedtuple("SCAFFOLD_client_state", ['global_round', 'model', 'model_delta', 'c_i', 'c_i_delta', 'c'])  # 客户端状态包含全局轮次、模型、模型增量、客户端的辅助变量c_i和其增量c_i_delta，以及全局辅助变量c

# 定义SCAFFOLD算法类，继承自FedAlgorithm
class SCAFFOLD(FedAlgorithm):
    def __init__(self, init_model, client_dataloaders, loss, loggers, config, device):
        # 调用父类的构造函数进行初始化
        super(SCAFFOLD, self).__init__(init_model, client_dataloaders, loss, loggers, config, device)
        self.n_workers = config.n_workers  # 总的客户端数量
        self.n_workers_per_round = config.n_workers_per_round  # 每轮参与训练的客户端数量
        if self.config.use_ray:
            ray.init()  # 如果配置中启用了Ray，则初始化Ray

    # 服务器初始化函数，初始化服务器状态
    def server_init(self, init_model):
        return SCAFFOLD_server_state(global_round=0, model=init_model,
                                     c=tuple(torch.zeros_like(p) for p in init_model.parameters()))  # 初始化服务器状态，c为全零张量

    # 客户端初始化函数，初始化客户端状态
    def client_init(self, server_state: SCAFFOLD_server_state, client_dataloader):
        return SCAFFOLD_client_state(global_round=server_state.global_round, model=server_state.model, model_delta=None,
                                     c_i=server_state.c, c_i_delta=None, c=server_state.c)

    # 客户端执行步骤函数，对活跃的客户端进行本地训练
    def clients_step(self, clients_state, weights, active_ids):
        active_clients = zip([clients_state[i] for i in active_ids], [self.client_dataloaders[i] for i in active_ids])
        if not self.config.use_ray:
            new_clients_state = [
                client_step(self.config, self.loss, self.device, client_state, client_dataloader)
                for client_state, client_dataloader in active_clients]
        else:
            new_clients_state = ray.get(
                [ray_dispatch.remote(self.config, self.loss, self.device, client_state, client_dataloader)
                 for client_state, client_dataloader in active_clients])
        # 更新每个客户端的状态
        for i, new_client_state in zip(active_ids, new_clients_state):
            clients_state[i] = new_client_state
        return clients_state

    # 服务器执行步骤函数，聚合客户端模型更新
    def server_step(self, server_state: SCAFFOLD_server_state, client_states: SCAFFOLD_client_state, weights, active_ids):
        active_clients = [client_states[i] for i in active_ids]  # 选出活跃的客户端状态
        c_delta = []  # 存储全局辅助变量c的更新值
        cc = [client_state.c_i_delta for client_state in active_clients]
        for ind in range(len(server_state.c)):
            # 处理int64和float数据类型的辅助变量
            c_delta.append(
                torch.mean(torch.stack([c_i_delta[ind].float() for c_i_delta in cc]), dim=0).to(server_state.c[ind].dtype)
            )
        c_delta = tuple(c_delta)  # 将c_delta转换为元组
        c = []  # 存储新的全局辅助变量c
        for param_1, param_2 in zip(server_state.c, c_delta):
            c.append(param_1 + param_2 * self.config.n_workers_per_round / self.n_workers)
        c = tuple(c)  # 将c转换为元组

        # 更新服务器状态，增加全局轮次并更新模型和辅助变量c
        new_server_state = SCAFFOLD_server_state(
            global_round=server_state.global_round + 1,
            model=weighted_sum_functions(
                [server_state.model] +
                [client_state.model_delta for client_state in active_clients],
                [1.] +
                [self.config.global_lr / self.n_workers_per_round] * self.n_workers_per_round
            ),
            c=c
        )
        return new_server_state

    # 客户端更新函数，用于更新客户端状态
    def clients_update(self, server_state: SCAFFOLD_server_state, clients_state: List[SCAFFOLD_client_state], active_ids):
        # 在client_step函数中更新c_i
        return [
            SCAFFOLD_client_state(global_round=server_state.global_round, model=server_state.model, model_delta=None,
                                  c_i=client.c_i, c_i_delta=None, c=server_state.c)
            for client in clients_state
        ]

# Ray远程函数，用于并行化客户端训练步骤
@ray.remote(num_gpus=.25)
def ray_dispatch(config, loss_fn, device, client_state: SCAFFOLD_client_state, client_dataloader):
    return client_step(config, loss_fn, device, client_state, client_dataloader)

# 客户端训练步骤函数，在本地数据集上训练模型
def client_step(config, loss_fn, device, client_state: SCAFFOLD_client_state, client_dataloader):
    f_local = copy.deepcopy(client_state.model)  # 深拷贝客户端模型，创建本地模型
    f_local.requires_grad_(True)  # 允许计算梯度
    f_initial = client_state.model  # 保存初始模型状态

    optimizer = torch.optim.SGD(f_local.parameters(), lr=config.local_lr, weight_decay=config.weight_decay)  # 初始化随机梯度下降优化器

    # 计算客户端的辅助变量差异
    c_i_c = tuple(param_1 - param_2 for param_1, param_2 in zip(client_state.c_i, client_state.c))

    # 本地训练循环
    for epoch in range(config.local_epoch):
        for data, label in client_dataloader:
            optimizer.zero_grad()  # 梯度归零
            data = data.to(device)
            label = label.to(device)
            loss = loss_fn(f_local(data), label)  # 计算损失

            # 添加线性项到损失函数
            loss_linear = 0.
            for param_1, param_2 in zip(f_local.parameters(), c_i_c):
                loss_linear -= torch.sum(param_1 * param_2)

            loss += loss_linear  # 更新损失函数

            loss.backward()  # 反向传播计算梯度
            if config.use_gradient_clip:
                torch.nn.utils.clip_grad_norm_(f_local.parameters(), config.gradient_clip_constant)  # 梯度裁剪
            optimizer.step()  # 更新模型参数

    # print(loss.item())  # 打印损失值（用于调试）
    # 更新辅助变量

    with torch.autograd.no_grad():
        model_delta = compute_model_delta(f_local, f_initial)  # 计算模型增量
        new_c_i = []
        for param_1, param_2 in zip(c_i_c, model_delta.parameters()):
            new_c_i.append(
                param_1 - param_2 / config.local_lr / config.local_epoch / config.client_step_per_epoch)  # 更新客户端辅助变量c_i
        new_c_i = tuple(new_c_i)
        c_i_delta = []
        for param_1, param_2 in zip(new_c_i, client_state.c_i):
            c_i_delta.append(param_1 - param_2)  # 计算客户端辅助变量增量c_i_delta
        c_i_delta = tuple(c_i_delta)

    # 不需要返回f_local和c
    return SCAFFOLD_client_state(global_round=client_state.global_round, model=None, model_delta=model_delta,
                                 c_i=new_c_i, c_i_delta=c_i_delta, c=None)
