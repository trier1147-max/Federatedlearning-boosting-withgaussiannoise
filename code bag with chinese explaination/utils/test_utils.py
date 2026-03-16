import torch  # 导入PyTorch库
import numpy as np  # 导入NumPy库，用于数值计算

# 定义一个监控函数，用于评估模型的参数范数
def make_monitor_fn():
    def evaluate_fn(model):
        # 计算模型所有参数的范数
        param_norm = torch.norm(torch.stack([torch.norm(param) for param in model.parameters()]))
        return [param_norm]  # 返回参数范数
    return evaluate_fn

# 定义一个评估函数，根据给定的评估类型计算模型的表现
def make_evaluate_fn(dataloader, device, eval_type="accuracy", n_classes=0, loss_fn=None):
    if eval_type == "accuracy":  # 如果评估类型是准确率
        def evaluate_fn(model):
            with torch.autograd.no_grad():  # 禁用梯度计算
                n_data = 0  # 初始化总数据量
                n_correct = 0  # 初始化总正确预测数量
                loss = 0  # 初始化总损失
                for data, label in dataloader:
                    data = data.to(device)  # 将数据移动到指定设备
                    label = label.to(device)  # 将标签移动到指定设备
                    f_data = model(data)  # 模型预测
                    loss += loss_fn(f_data, label).item() * data.shape[0]  # 计算损失并累加
                    pred = f_data.argmax(dim=1, keepdim=True)  # 获取预测的最大概率索引
                    n_correct += pred.eq(label.view_as(pred)).sum().item()  # 累加正确预测的数量
                    n_data += data.shape[0]  # 累加数据量
            return [np.true_divide(n_correct, n_data), np.true_divide(loss, n_data)]  # 返回准确率和平均损失
    elif eval_type == "class_wise_accuracy":  # 如果评估类型是按类别的准确率
        def evaluate_fn(model):
            correct_hist = torch.zeros(n_classes).to(device)  # 初始化每个类别的正确预测数量
            label_hist = torch.zeros(n_classes).to(device)  # 初始化每个类别的标签数量
            for data, label in dataloader:
                data = data.to(device)  # 将数据移动到指定设备
                label = label.to(device)  # 将标签移动到指定设备
                label_hist += torch.histc(label.float(), bins=n_classes, max=n_classes)  # 统计每个类别的标签数量
                f_data = model(data)  # 模型预测
                pred = f_data.argmax(dim=1, keepdim=True)  # 获取预测的最大概率索引
                correct_index = pred.eq(label.view_as(pred)).squeeze()  # 获取正确预测的索引
                label_correct = label[correct_index]  # 获取正确预测的标签
                correct_hist += torch.histc(label_correct.float(), bins=n_classes, max=n_classes)  # 统计每个类别的正确预测数量

            correct_rate_hist = correct_hist / label_hist  # 计算每个类别的正确率
            return [correct_rate_hist.cpu().numpy()]  # 返回每个类别的正确率
    else:
        raise NotImplementedError  # 如果评估类型未实现，抛出异常

    return evaluate_fn  # 返回评估函数
