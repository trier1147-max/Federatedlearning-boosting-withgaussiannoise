import torch  # 导入PyTorch库
import numpy as np  # 导入NumPy库，用于数值计算
import ray  # 导入Ray库，用于分布式计算
import copy  # 导入copy模块，用于对象的深拷贝

# 从梯度列表中获取展平的梯度
def get_flat_grad_from(grad):
    flat_grad = torch.cat([torch.flatten(p) for p in grad])  # 将每个梯度张量展平并拼接成一个大张量
    return flat_grad

# 将展平的参数设置回模型的参数中
def set_flat_params_to(model, flat_params):
    prev_ind = 0  # 初始化索引
    for param in model:  # 遍历模型中的每个参数
        flat_size = int(np.prod(list(param.size())))  # 计算参数的元素总数
        # 从展平的参数中提取出对应的大小并重塑为参数的形状，然后复制到参数的数据中
        param.data.copy_(flat_params[prev_ind:prev_ind + flat_size].view(param.size()))
        prev_ind += flat_size  # 更新索引

# 计算多个梯度的平均值
def average_grad(grads):
    # 将每个梯度展平成张量
    flat_grads = []
    for grad in grads:
        flat_grads.append(get_flat_grad_from(grad))

    average_flat_grad = torch.mean(torch.stack(flat_grads), dim=0)  # 计算展平梯度的平均值
    grad_0 = grads[0]
    average_grad_a = []
    for p in grad_0:
        average_grad_a.append(torch.zeros_like(p))  # 初始化一个与grad_0相同大小的零张量

    set_flat_params_to(average_grad_a, average_flat_grad)  # 将平均梯度设置回参数
    return average_grad_a

# 计算多个模型的加权和
def weighted_sum_functions(models, weights):
    # 确保 "weights" 的和为1
    # sum_weights = sum(weights)
    # weights = [weight/sum_weights for weight in weights]

    if weights is None:
        weights = [1./len(models)]*len(models)  # 如果没有提供权重，默认每个模型的权重相等

    average_model = copy.deepcopy(models[0])  # 创建第一个模型的深拷贝作为平均模型
    sds = [model.state_dict() for model in models]  # 获取每个模型的状态字典
    average_sd = sds[0]
    for key in sds[0]:
        # 对每个参数进行加权求和
        if sds[0][key].dtype is torch.int64:
            average_sd[key] = torch.sum(torch.stack([sd[key].float() * weight for sd, weight in zip(sds, weights)]), dim=0).to(torch.int64)
        else:
            average_sd[key] = torch.sum(torch.stack([sd[key] * weight for sd, weight in zip(sds, weights)]), dim=0)
    average_model.load_state_dict(average_sd)  # 将计算后的参数加载回平均模型
    return average_model

# 计算两个模型之间的参数差异
def compute_model_delta(model_1, model_2):
    sd1 = model_1.state_dict()  # 获取模型1的状态字典
    sd2 = model_2.state_dict()  # 获取模型2的状态字典

    for key in sd1:
        sd1[key] = sd1[key] - sd2[key]  # 计算每个参数的差异
    model_1.load_state_dict(sd1)  # 将差异更新回模型1
    return model_1

# 保存模型（此处为空函数，占位用）
def save_model(args, fed_learner):
    return

# 评估模型在数据加载器上的损失
def _evaluate(loss_fn, device, model, dataloader):
    loss = torch.zeros(1).to(device)  # 初始化损失为零
    for data, label in dataloader:
        data = data.to(device)  # 将数据移动到指定设备（如GPU）
        label = label.to(device)  # 将标签移动到指定设备
        loss += loss_fn(model(data), label)  # 累加损失

    return loss.item()  # 返回损失值

# 使用Ray分布式评估模型在数据加载器上的损失
@ray.remote(num_gpus=.3, num_cpus=4)
def _evaluate_ray(loss_fn, device, model, dataloader):
    loss = torch.zeros(1).to(device)  # 初始化损失为零
    for data, label in dataloader:
        data = data.to(device)  # 将数据移动到指定设备
        label = label.to(device)  # 将标签移动到指定设备
        loss += loss_fn(model(data), label)  # 累加损失

    return loss.item()  # 返回损失值
