from api import FedAlgorithm  # 从api模块导入联邦算法的基类FedAlgorithm
import ray  # 导入Ray库，用于分布式计算
from collections import namedtuple  # 导入namedtuple，用于创建简单的不可变类
from utils.model_utils import FunctionEnsemble, Residual  # 从utils.model_utils导入FunctionEnsemble和Residual类
import torch  # 导入PyTorch库，用于深度学习中的张量操作
from torch.optim import Adam  # 从PyTorch的优化器模块导入Adam优化器
import copy  # 导入copy模块，用于深拷贝Python对象
from tqdm import trange  # 导入trange函数，用于进度条显示
from utils.data_utils import LocalDataset  # 从utils.data_utils导入LocalDataset类
from torch.utils.data.dataloader import DataLoader  # 从torch.utils.data导入DataLoader类，用于批量数据加载

# 定义服务器和客户端状态的数据结构，使用namedtuple
FFGB_D_server_state = namedtuple("FFGB_D_server_state", ['global_round', 'model'])  # 服务器状态包含全局轮次和模型
FFGB_D_client_state = namedtuple("FFGB_D_client_state", ['global_round', 'model', 'model_delta'])  # 客户端状态包含全局轮次、模型和模型增量

# 定义oracle配置的数据结构，使用namedtuple
oracle_config = namedtuple("oracle_config", ['epoch', 'weight_decay', 'lr'])  # oracle配置包含训练轮数、权重衰减和学习率

# 定义联邦函数梯度提升算法的蒸馏版本类，继承自FedAlgorithm
class FFGB_D(FedAlgorithm):
    def __init__(self, init_model, make_model, client_dataloaders, distill_dataloader, Dx_loss, loggers, config, device):
        # 调用父类的构造函数进行初始化
        super(FFGB_D, self).__init__(init_model, client_dataloaders, None, loggers, config, device)
        self.distill_dataloader = distill_dataloader  # 蒸馏数据加载器，用于知识蒸馏
        self.make_model = make_model  # 用于创建新模型的函数
        self.Dx_loss = Dx_loss  # 定义损失函数

        # 差分隐私参数
        self.noise_scale = config.initial_noise_scale  # 初始化噪声尺度
        self.noise_decay_factor = config.noise_decay_factor  # 噪声缩减因子
        self.loss_history = []  # 用于跟踪模型损失

        if self.config.use_ray:
            ray.init()  # 如果配置中启用了Ray，则初始化Ray

    # 服务器初始化函数，初始化服务器状态
    def server_init(self, init_model):
        return FFGB_D_server_state(global_round=1, model=init_model)

    # 客户端初始化函数，初始化客户端状态
    def client_init(self, server_state, client_dataloader):
        return FFGB_D_client_state(global_round=server_state.global_round, model=server_state.model, model_delta=None)

    # 客户端执行步骤函数，对活跃的客户端进行本地训练
    def clients_step(self, clients_state, weights, active_ids):
        # 选出活跃的客户端及其对应的数据加载器
        active_clients = zip([clients_state[i] for i in active_ids], [self.client_dataloaders[i] for i in active_ids])
        # 如果未使用Ray，则在本地逐个对客户端进行训练
        if not self.config.use_ray:
            new_clients_state = [client_step(self.config, self.make_model, self.Dx_loss, client_state, client_dataloader, self.device,self.noise_scale)
                                 for client_state, client_dataloader in active_clients]
        else:
            # 如果使用了Ray，则进行分布式训练
            new_clients_state = ray.get(
                [ray_dispatch.remote(self.config, self.make_model, self.Dx_loss, client_state, client_dataloader, self.device,self.noise_scale)
                for client_state, client_dataloader in active_clients])
        # 更新每个客户端的状态
        for i, new_client_state in zip(active_ids, new_clients_state):
            clients_state[i] = new_client_state
        return clients_state

    # 服务器执行步骤函数，聚合客户端模型更新
    def server_step(self, server_state, client_states, weights, active_ids):
        active_clients = [client_states[i] for i in active_ids]  # 选出活跃的客户端状态
        new_model = copy.deepcopy(server_state.model)  # 深拷贝服务器模型，创建新模型
        f = FunctionEnsemble()  # 创建一个模型集合对象，用于知识蒸馏

        # 添加每个客户端的模型增量到模型集合中
        for client_state in active_clients:
            f.add_ensemble(client_state.model_delta)

        f.rescale_weights(1./len(active_clients))  # 对集合中的模型权重进行归一化
        f.add_function(server_state.model, 1.)  # 添加服务器的模型到集合中

        # 配置蒸馏过程的参数
        distill_config = oracle_config(
            epoch=self.config.distill_oracle_epoch,
            weight_decay=self.config.distill_oracle_weight_decay,
            lr=self.config.distill_oracle_lr
        )

        # 动态调整噪声尺度
        if len(self.loss_history) >= 3 and self.loss_history[-1] < self.loss_history[-2] < self.loss_history[-3]:
            self.noise_scale *= self.noise_decay_factor  # 连续三轮损失减少时，缩减噪声尺度


        # 根据数据集类型选择合适的蒸馏方法
        if 'emnist-digit' == self.config.dataset_distill or 'emnist-letter' == self.config.dataset_distill:
            # 为知识蒸馏创建一个新的数据加载器，避免重复计算目标函数
            print('create a new dataloader for efficient knowledge distillation')
            target = f  # 目标为模型集合f
            distill_dataloader = new_dataloader_from_target(target, self.distill_dataloader, self.device)
            # 使用新的数据加载器生成新模型
            new_model = oracle_from_dataloader(distill_config, new_model, distill_dataloader, self.device)
        else:
            # 根据配置选择不同的蒸馏方法
            if self.config.distill_oracle == "kl":
                oracle = kl_oracle  # Kullback-Leibler散度蒸馏
                target = f  # 目标为模型集合f
            elif self.config.distill_oracle == "l2":
                oracle = l2_oracle  # L2范数蒸馏
                target = lambda data, label: f(data)  # 使用f的输出作为目标
            else:
                return NotImplementedError  # 如果配置不匹配，返回未实现错误
            new_model = oracle(distill_config, target, new_model, self.distill_dataloader, self.device)

        # 更新损失历史
        current_loss = check_loss(f, self.distill_dataloader, self.device)
        self.loss_history.append(current_loss)


        # 更新服务器状态，增加全局轮次并更新模型
        new_server_state = FFGB_D_server_state(
            global_round=server_state.global_round + 1,
            model=new_model
        )
        return new_server_state


    # 客户端更新函数，用于更新客户端状态
    def clients_update(self, server_state, clients_state, active_ids):
        return [FFGB_D_client_state(global_round=server_state.global_round, model=server_state.model, model_delta=None) for client_state in clients_state]

# 创建自适应高斯噪声函数
def add_adaptive_gaussian_noise(gradient, noise_scale):
    noise = torch.normal(0, noise_scale, size=gradient.shape).to(gradient.device)
    return gradient + noise



# 创建一个新的数据加载器，用于知识蒸馏，避免重复计算目标
def new_dataloader_from_target(target, distill_dataloader, device):
    labels = []  # 存储生成的目标标签
    for data, _ in distill_dataloader:
        labels.append(target(data.to(device)))  # 使用目标函数生成标签

    labels = torch.cat(labels).to('cpu')  # 将标签转换为CPU张量
    new_dataset = LocalDataset(distill_dataloader.dataset.data.numpy(),
                               labels, train=True, transform=distill_dataloader.dataset.transform)  # 创建新的本地数据集
    return DataLoader(new_dataset, distill_dataloader.batch_size, shuffle=True, num_workers=distill_dataloader.num_workers)


# Ray远程函数，用于并行化客户端训练步骤
@ray.remote(num_gpus=.15)
def ray_dispatch(config, make_model, Dx_loss_fn, client_state: FFGB_D_client_state, client_dataloader, device, noise_scale):
    return client_step(config, make_model, Dx_loss_fn, client_state, client_dataloader, device,noise_scale)


# 客户端训练步骤函数，在本地数据集上训练模型
def client_step(config, make_model, Dx_loss_fn, client_state: FFGB_D_client_state, client_dataloader, device, noise_scale):
    f_inc = FunctionEnsemble()  # 创建一个模型集合对象，用于知识蒸馏
    residual = Residual()  # 创建残差对象，用于损失计算
    for local_iter in range(config.local_steps):
        # 定义函数梯度计算方法
        def func_grad(data, label):
            f_data = client_state.model(data) + f_inc(data)  # 模型输出加上模型增量
            return add_adaptive_gaussian_noise(Dx_loss_fn(f_data, label) + config.f_l2_reg * f_data, noise_scale)  # 计算加上L2正则项的损失和高斯噪声
            #return Dx_loss_fn(f_data, label) + config.f_l2_reg * f_data  # 计算加上L2正则项的损失

        # 配置弱学习器的参数
        weak_learner_config = oracle_config(
            epoch=config.weak_learner_epoch,
            weight_decay=config.weak_learner_weight_decay,
            lr=config.weak_learner_lr
        )


        # 使用L2范数蒸馏方法生成弱学习器
        h = l2_oracle(weak_learner_config, func_grad, make_model(), client_dataloader, device)

        if h is None:
            raise ValueError("The weak learner was not properly initialized.")

        #for param in h.parameters():
        #    param.grad = add_adaptive_gaussian_noise(param.grad, noise_scale)

        f_inc.add_function(h, -config.functional_lr)  # 将弱学习器添加到模型增量中

    # 返回更新后的客户端状态
    return FFGB_D_client_state(global_round=client_state.global_round, model=None, model_delta=f_inc)


# 检查模型在给定数据加载器上的损失
def check_loss(f, dataloader, device):
    with torch.autograd.no_grad():
        loss_fn = torch.nn.CrossEntropyLoss()  # 使用交叉熵损失函数
        loss_average = torch.zeros(1).to(device)  # 初始化平均损失
        n_sample = 0  # 初始化样本数
        for data, label in dataloader:
            data = data.to(device)
            label = label.to(device)
            f_data = f(data)  # 计算模型输出
            n_sample += data.shape[0]
            loss_average += loss_fn(f_data, label) * data.shape[0]  # 累加损失
        loss_average /= n_sample  # 计算平均损失
    return loss_average.item()


# 检查两个分布之间的KL散度
def check_kl(config, f_0, f_inc: FunctionEnsemble, dataloader, device):
    kl = lambda p, q: torch.mean(torch.sum(p * (p.log() - q.log()), dim=1))  # 定义KL散度计算公式
    softmax = torch.nn.Softmax(dim=1)  # 使用Softmax函数
    with torch.autograd.no_grad():
        kl_average = torch.zeros(1)  # 初始化平均KL散度
        n_sample = 0  # 初始化样本数
        for data, _ in dataloader:
            data = data.to(device)
            f_0_data = f_0(data)
            f_inc_data = f_inc(data)
            n_sample += data.shape[0]
            kl_average += kl(softmax(f_0_data), softmax(f_inc_data + f_0_data))  # 计算并累加KL散度
        kl_average /= n_sample  # 计算平均KL散度
        print(kl_average.item())


# 使用线搜索方法寻找合适的步长
def ls_oracle(config, f_0, f_inc: FunctionEnsemble, dataloader, device):
    kl = lambda p, q: torch.sum(torch.sum(p * (p.log() - q.log()), dim=1))  # 定义KL散度计算公式
    softmax = torch.nn.Softmax(dim=1)  # 使用Softmax函数
    with torch.autograd.no_grad():
        scale = 1.  # 初始化步长
        while True:
            kl_average = 0  # 初始化KL散度平均值
            n_sample = 0  # 初始化样本数
            for data, _ in dataloader:
                data = data.to(device)
                n_sample += data.shape[0]
                f_0_data = f_0(data)
                f_inc_data = f_inc(data)
                kl_average += kl(softmax(f_0_data), softmax(f_inc_data + scale*f_0_data))  # 计算并累加KL散度
            kl_average /= n_sample  # 计算平均KL散度
            if kl_average <= config.max_kl:
                break  # 如果KL散度满足要求，退出循环
            else:
                scale *= .5  # 否则减小步长
        f_inc.rescale_weight(scale)  # 调整模型集合的权重


# L2范数蒸馏方法，用于生成弱学习器
def l2_oracle(config: oracle_config, target, h, dataloader, device):
    h.requires_grad_(True)  # 允许计算梯度
    optimizer = Adam(h.parameters(), lr=config.lr, weight_decay=config.weight_decay)  # 使用Adam优化器
    mse_loss = torch.nn.MSELoss()  # 使用均方误差损失函数
    epoch_loss_0 = 0.  # 初始化第一个epoch的损失
    for epoch in range(config.epoch):
        epoch_loss = 0.  # 初始化当前epoch的损失
        for data, label in dataloader:
            optimizer.zero_grad()  # 梯度归零
            data = data.to(device)
            label = label.to(device)
            loss = mse_loss(target(data, label).detach(), h(data))  # 计算损失
            loss.backward()  # 反向传播计算梯度
            torch.nn.utils.clip_grad_norm_(parameters=h.parameters(), max_norm=5)  # 梯度裁剪
            optimizer.step()  # 更新模型参数
            epoch_loss += loss.item()  # 累加当前epoch的损失
        if epoch == 0:
            epoch_loss_0 = epoch_loss  # 保存第一个epoch的损失
    h.requires_grad_(False)  # 训练完成后禁用梯度计算
    return h


# 使用数据加载器进行蒸馏训练，生成新模型
def oracle_from_dataloader(config: oracle_config, h, dataloader, device):
    h.requires_grad_(True)  # 允许计算梯度
    optimizer = Adam(h.parameters(), lr=config.lr, weight_decay=config.weight_decay)  # 使用Adam优化器
    mse_loss = torch.nn.MSELoss()  # 使用均方误差损失函数
    epoch_loss_0 = 0.  # 初始化第一个epoch的损失
    for epoch in range(config.epoch):
        epoch_loss = 0.  # 初始化当前epoch的损失
        for data, label in dataloader:
            optimizer.zero_grad()  # 梯度归零
            data = data.to(device)
            label = label.to(device)
            loss = mse_loss(label, h(data))  # 计算损失
            loss.backward()  # 反向传播计算梯度
            torch.nn.utils.clip_grad_norm_(parameters=h.parameters(), max_norm=5)  # 梯度裁剪
            optimizer.step()  # 更新模型参数
            epoch_loss += loss.item()  # 累加当前epoch的损失
        if epoch == 0:
            epoch_loss_0 = epoch_loss  # 保存第一个epoch的损失
    h.requires_grad_(False)  # 训练完成后禁用梯度计算
    return h


# 使用KL散度进行蒸馏训练，生成新模型
def kl_oracle(config: oracle_config, f_0: FunctionEnsemble, h, dataloader, device):
    h.requires_grad_(True)  # 允许计算梯度
    optimizer = Adam(h.parameters(), lr=config.lr, weight_decay=config.weight_decay)  # 使用Adam优化器
    kl_loss = lambda p, q: torch.mean(torch.sum(p*(p.log() - q.log()), dim=1))  # 定义KL散度损失函数
    softmax = torch.nn.Softmax(dim=1)  # 使用Softmax函数

    for _ in trange(config.epoch):  # 使用进度条显示训练过程
        kl_1 = 0.  # 初始化KL散度
        for data, _ in dataloader:
            optimizer.zero_grad()  # 梯度归零
            data = data.to(device)
            loss = kl_loss(softmax(f_0(data)), softmax(h(data)))  # 计算KL散度损失
            kl_1 += loss.item() * data.shape[0]  # 累加KL散度
            loss.backward()  # 反向传播计算梯度
            torch.nn.utils.clip_grad_norm_(parameters=h.parameters(), max_norm=5)  # 梯度裁剪
            optimizer.step()  # 更新模型参数

    h.requires_grad_(False)  # 训练完成后禁用梯度计算

    return h
