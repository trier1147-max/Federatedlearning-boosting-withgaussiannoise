import torch  # 导入PyTorch库
import numpy as np  # 导入NumPy库，用于数值计算

# 定义一个日志记录器类，用于记录模型训练过程中的评估指标
class Logger:
    def __init__(self, writer, test_fn, test_metric='accuracy'):
        self.writer = writer  # 记录器，用于写入日志
        self.test_metric = test_metric  # 测试指标，默认为'accuracy'
        self.test_fn = test_fn  # 测试函数，用于计算评估指标

    def log(self, step, model):
        metric = self.test_fn(model)  # 使用测试函数计算评估指标
        if len(metric) == 1:
            t_accuracy = metric[0]  # 只有测试准确率
        elif len(metric) == 2:
            t_accuracy, t_loss = metric  # 测试准确率和测试损失
        elif len(metric) == 4:
            t_accuracy, t_loss, tr_accuracy, tr_loss = metric  # 测试和训练的准确率和损失
        else:
            raise NotImplementedError  # 未实现的情况

        if self.test_metric == 'accuracy':
            # 记录准确率和损失
            self.writer.add_scalar("correct rate vs round/test", t_accuracy, step)
            if 't_loss' in locals(): self.writer.add_scalar("loss vs round/test", t_loss, step)
            if 'tr_accuracy' in locals(): self.writer.add_scalar("correct rate vs round/train", tr_accuracy, step)
            if 'tr_loss' in locals(): self.writer.add_scalar("loss vs round/train", tr_loss, step)

        elif self.test_metric == 'class_wise_accuracy':
            n_classes = len(t_accuracy)
            for i in range(n_classes):
                # 记录每个类别的准确率和损失
                self.writer.add_scalar(f"class-wise correct rate vs round/test/class_{i}", t_accuracy[i], step)
                if 't_loss' in locals(): self.writer.add_scalar(f"class-wise loss vs round/test/class_{i}", t_loss[i], step)
                if 'tr_accuracy' in locals(): self.writer.add_scalar(f"class-wise correct rate vs round/test/class_{i}", tr_accuracy[i], step)
                if 'tr_loss' in locals(): self.writer.add_scalar(f"class-wise loss vs round/test/class_{i}", tr_loss[i], step)
        elif self.test_metric == 'model_monitor':
            self.writer.add_scalar("model param norm vs round", metric[0], step)  # 记录模型参数的范数
        else:
            raise NotImplementedError  # 未实现的情况

# 创建一个监控函数，用于评估模型的参数范数
def make_monitor_fn():
    def evaluate_fn(model):
        # 计算模型所有参数的范数
        param_norm = torch.norm(torch.stack([torch.norm(param) for param in model.parameters()]))
        return [param_norm]
    return evaluate_fn

# 创建一个评估函数，用于评估模型在数据集上的表现
def make_evaluate_fn(dataloader, device, eval_type="accuracy", n_classes=0, loss_fn=None):
    if eval_type == "accuracy":
        def evaluate_fn(model):
            with torch.autograd.no_grad():  # 禁用梯度计算
                n_data = 0  # 总数据量
                n_correct = 0  # 总正确预测数量
                loss = 0  # 总损失
                for data, label in dataloader:
                    data = data.to(device)  # 将数据移动到指定设备
                    label = label.to(device)  # 将标签移动到指定设备
                    f_data = model(data)  # 模型预测
                    loss += loss_fn(f_data, label).item() * data.shape[0]  # 计算损失并累加
                    pred = f_data.argmax(dim=1, keepdim=True)  # 获取预测的最大概率索引
                    n_correct += pred.eq(label.view_as(pred)).sum().item()  # 累加正确预测的数量
                    n_data += data.shape[0]  # 累加数据量
            return [np.true_divide(n_correct, n_data), np.true_divide(loss, n_data)]  # 返回准确率和平均损失
    elif eval_type == "class_wise_accuracy":
        def evaluate_fn(model):
            correct_hist = torch.zeros(n_classes).to(device)  # 初始化每个类别的正确预测数量
            label_hist = torch.zeros(n_classes).to(device)  # 初始化每个类别的标签数量
            for data, label in dataloader:
                data = data.to(device)  # 将数据移动到指定设备
                label = label.to(device)  # 将标签移动到指定设备
                label_hist += torch.histc(label, n_classes, max=n_classes)  # 统计每个类别的标签数量
                f_data = model(data)  # 模型预测
                pred = f_data.argmax(dim=1, keepdim=True)  # 获取预测的最大概率索引
                correct_index = pred.eq(label.view_as(pred)).squeeze()  # 获取正确预测的索引
                label_correct = label[correct_index]  # 获取正确预测的标签
                correct_hist += torch.histc(label_correct, n_classes, max=n_classes)  # 统计每个类别的正确预测数量

            correct_rate_hist = correct_hist / label_hist  # 计算每个类别的正确率
            return [correct_rate_hist.cpu().numpy()]  # 返回每个类别的正确率
    else:
        raise NotImplementedError  # 未实现的情况

    return evaluate_fn  # 返回评估函数
