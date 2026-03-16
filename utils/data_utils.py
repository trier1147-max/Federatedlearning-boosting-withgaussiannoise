import torch  # 导入PyTorch库
import numpy as np  # 导入NumPy库，用于数值计算
import torchvision.datasets as datasets  # 导入torchvision的数据集模块
from torchvision.datasets import VisionDataset  # 导入VisionDataset基类
from torchvision import transforms  # 导入数据预处理模块
from torch.utils.data import DataLoader  # 导入数据加载器
from PIL import Image  # 导入PIL库用于图像处理

# 定义函数获取辅助数据集
def get_auxiliary_data(config, transforms, dataset, n_classes, n_aux):
    # 输出一个辅助数据集，每个类别n_aux个样本
    # 输出为一个包含元组(data, label)的列表
    data = dataset.data
    label = dataset.targets

    aux_data = []
    for c in range(n_classes):
        mask_c = label == c  # 选择属于类别c的样本
        data_c = data[mask_c.numpy()]
        label_c = label[mask_c]
        assert(len(data_c) > n_aux)  # 确保样本数量大于n_aux
        aux_data_c = data_c[:n_aux]  # 选择前n_aux个样本
        aux_label_c = label_c[:n_aux]

        aux_data_c = torch.stack([transforms(aux_data_c[i]) for i in range(n_aux)])
        aux_data.append((aux_data_c, aux_label_c))  # 将转换后的数据和标签存入列表

    return aux_data

# 定义函数创建不平衡数据集
def create_imbalance(dataset, reduce_classes=(0,), reduce_to_ratio=.2):
    data = dataset.data
    label = dataset.targets

    reduce_mask = torch.zeros(data.shape[0], dtype=torch.bool)
    for reduce_class in reduce_classes:
        reduce_mask = torch.logical_or(reduce_mask, label == reduce_class)
    preserve_mask = torch.logical_not(reduce_mask)

    label_reduce = label[reduce_mask]
    len_reduce = label_reduce.shape[0]
    label_reduce = label_reduce[:max(1, int(len_reduce * reduce_to_ratio))]
    label_preserve = label[preserve_mask]

    label = torch.cat([label_reduce, label_preserve], dim=0)

    preserve_mask_np = preserve_mask.numpy()
    reduce_mask_np = reduce_mask.numpy()

    data_reduce = data[reduce_mask_np]
    data_reduce = data_reduce[:max(1, int(len_reduce * reduce_to_ratio))]
    data_preserve = data[preserve_mask_np]

    data = np.concatenate([data_reduce, data_preserve], axis=0)

    remain_len = label.shape[0]

    rand_index = torch.randperm(remain_len)
    rand_index_np = rand_index.numpy()

    dataset.data = data[rand_index_np]
    dataset.targets = label[rand_index]

    return dataset

# 定义函数加载数据集
def load_dataset(dataset):
    if dataset == "cifar10":
        dataset_train = datasets.CIFAR10(root='datasets/' + dataset, download=True)
        dataset_train.targets = torch.as_tensor(np.array(dataset_train.targets)).long()
        dataset_test = datasets.CIFAR10(root='datasets/' + dataset, train=False, download=True)
        dataset_test.targets = torch.as_tensor(np.array(dataset_test.targets)).long()
        n_classes = 10
        n_channels = 3
        img_size = 32
    elif dataset == "cifar100":
        dataset_train = datasets.CIFAR100(root='datasets/' + dataset, download=True)
        dataset_train.targets = torch.as_tensor(np.array(dataset_train.targets)).long()
        dataset_test = datasets.CIFAR100(root='datasets/' + dataset, train=False, download=True)
        dataset_test.targets = torch.as_tensor(np.array(dataset_test.targets)).long()
        n_classes = 100
        n_channels = 3
        img_size = 32
    elif dataset == "mnist":
        dataset_train = datasets.MNIST(root='datasets/' + dataset, download=True)
        dataset_train.targets = torch.as_tensor(np.array(dataset_train.targets))
        dataset_test = datasets.MNIST(root='datasets/' + dataset, train=False, download=True)
        dataset_test.targets = torch.as_tensor(np.array(dataset_test.targets))
        n_classes = 10
        n_channels = 1
        img_size = 28
    elif dataset == "fashion-mnist":
        dataset_train = datasets.FashionMNIST(root='datasets/' + dataset, download=True)
        dataset_train.targets = torch.as_tensor(np.array(dataset_train.targets))
        dataset_test = datasets.FashionMNIST(root='datasets/' + dataset, train=False, download=True)
        dataset_test.targets = torch.as_tensor(np.array(dataset_test.targets))
        n_classes = 10
        n_channels = 1
        img_size = 28
    elif dataset == "emnist-letter":
        dataset_train = datasets.EMNIST(root='datasets/' + "emnist", split="letters", download=True)
        dataset_train.targets = torch.as_tensor(np.array(dataset_train.targets)) - 1
        dataset_test = datasets.EMNIST(root='datasets/' + "emnist", split="letters", train=False, download=True)
        dataset_test.targets = torch.as_tensor(np.array(dataset_test.targets)) - 1
        n_classes = 26
        n_channels = 1
        img_size = 28
    elif dataset == "emnist-digit":
        dataset_train = datasets.EMNIST(root='datasets/' + "emnist", split="digits", download=True)
        dataset_train.targets = torch.as_tensor(np.array(dataset_train.targets))
        dataset_test = datasets.EMNIST(root='datasets/' + "emnist", split="digits", train=False, download=True)
        dataset_test.targets = torch.as_tensor(np.array(dataset_test.targets))
        n_classes = 10
        n_channels = 1
        img_size = 28
    else:
        raise NotImplementedError

    return dataset_train, dataset_test, n_classes, n_channels, img_size

# 定义函数分割数据集
def split_dataset(args, dataset: VisionDataset, transform=None):
    data = dataset.data
    data = data.numpy() if torch.is_tensor(data) is True else data
    label = dataset.targets.long()
    n_workers = args.n_workers
    homo_ratio = args.homo_ratio

    # 如果只有一个工作节点，不需要分割数据集
    if n_workers == 1:
        return [make_dataset(data, label, dataset.train, transform)]

    if args.heterogeneity == 'mix':
        n_data = data.shape[0]

        n_homo_data = int(n_data * homo_ratio)
        n_homo_data = n_homo_data - n_homo_data % n_workers
        n_data = n_data - n_data % n_workers

        if n_homo_data > 0:
            data_homo, label_homo = data[0:n_homo_data], label[0:n_homo_data]
            data_homo_list, label_homo_list = np.split(data_homo, n_workers), label_homo.chunk(n_workers)

        if n_homo_data < n_data:
            data_hetero, label_hetero = data[n_homo_data:n_data], label[n_homo_data:n_data]
            label_hetero_sorted, index = torch.sort(label_hetero)
            data_hetero_sorted = data_hetero[index]

            data_hetero_list, label_hetero_list = np.split(data_hetero_sorted, n_workers), label_hetero_sorted.chunk(n_workers)

        if 0 < n_homo_data < n_data:
            data_list = [np.concatenate([data_homo, data_hetero], axis=0) for data_homo, data_hetero in zip(data_homo_list, data_hetero_list)]
            label_list = [torch.cat([label_homo, label_hetero], dim=0) for label_homo, label_hetero in zip(label_homo_list, label_hetero_list)]
        elif n_homo_data < n_data:
            data_list = data_hetero_list
            label_list = label_hetero_list
        else:
            data_list = data_homo_list
            label_list = label_homo_list

    elif args.heterogeneity == 'dir':
        n_cls = (int(torch.max(label))) + 1
        n_data = data.shape[0]

        cls_priors = np.random.dirichlet(alpha=[args.dir_level] * n_cls, size=n_workers)
        prior_cumsum = np.cumsum(cls_priors, axis=1)
        idx_list = [np.where(label == i)[0] for i in range(n_cls)]
        cls_amount = [len(idx_list[i]) for i in range(n_cls)]
        idx_worker = [[None] for i in range(n_workers)]

        for curr_worker in range(n_workers):
            for data_sample in range(n_data // n_workers):
                curr_prior = prior_cumsum[curr_worker]
                cls_label = np.argmax(np.random.uniform() <= curr_prior)
                while cls_amount[cls_label] <= 0:
                    # 如果样本用尽
                    correction = [[1 - cls_priors[i, cls_label]] * n_cls for i in range(n_workers)]
                    cls_priors = cls_priors / correction
                    cls_priors[:, cls_label] = [0] * n_workers
                    curr_prior = np.cumsum(cls_priors, axis=1)
                    cls_label = np.argmax(np.random.uniform() <= curr_prior)

                cls_amount[cls_label] -= 1
                if idx_worker[curr_worker] == [None]:
                    idx_worker[curr_worker] = [idx_list[cls_label][0]]
                else:
                    idx_worker[curr_worker] = idx_worker[curr_worker] + [idx_list[cls_label][0]]

                idx_list[cls_label] = idx_list[cls_label][1::]
        data_list = [data[idx_worker[curr_worker]] for curr_worker in range(n_workers)]
        label_list = [label[idx_worker[curr_worker]] for curr_worker in range(n_workers)]
    else:
        raise ValueError("heterogeneity should be mix or dir")

    return [make_dataset(_data, _label, dataset.train, transform) for _data, _label in zip(data_list, label_list)]

# 定义本地数据集类
class LocalDataset(VisionDataset):
    def __init__(self, data, label, train, transform=None, root: str = ""):
        super().__init__(root, transform)
        self.data = data
        self.label = label
        self.transform = transform
        self.train = train
        assert data.shape[0] == label.shape[0]

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, item):
        sample = self.data[item]
        sample = Image.fromarray(sample)

        if self.transform:
            sample = self.transform(sample)
        return sample, self.label[item]

# 辅助函数，创建数据集
def make_dataset(data, label, train, transform):
    return LocalDataset(data, label, train, transform)

# 定义归一化参数
normalize_cifar10 = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
normalize_mnist = transforms.Normalize(mean=(0.1307,), std=(0.3081,))

# 定义数据转换函数
def make_transforms(args, dataset, train=True):
    if dataset == "cifar10" or dataset == "cifar100":
        if train:
            if not args.no_data_augmentation:
                transform = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomCrop(32, padding=4),
                    transforms.ToTensor(),
                    normalize_cifar10,
                ])
            else:
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    normalize_cifar10,
                ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                normalize_cifar10,
            ])
    elif dataset == "mnist":
        if train:
            if not args.no_data_augmentation:
                transform = transforms.Compose([
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomCrop(32, padding=4),
                    transforms.ToTensor(),
                    normalize_mnist,
                ])
            else:
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    normalize_mnist,
                ])
        else:
            transform = transforms.Compose([
                transforms.ToTensor(),
                normalize_mnist,
            ])
    elif dataset == "fashion-mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
    elif dataset == "emnist-letter" or "emnist-digit":
        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
    else:
        raise NotImplementedError

    return transform

# 定义数据加载器函数
def make_dataloader(args, type, dataset: LocalDataset, shuffle=True):
    if type == "train":
        if '-d' in args.learner:
            dataloader = DataLoader(dataset, batch_size=args.local_dataloader_batch_size, shuffle=True, num_workers=0)
        else:
            batch_size = dataset.data.shape[0] // args.client_step_per_epoch
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    elif type == "test":
        dataloader = DataLoader(dataset, batch_size=args.test_batch_size, shuffle=False, num_workers=4)
    elif type == "distill":
        dataloader = DataLoader(dataset, batch_size=args.distill_dataloader_batch_size, shuffle=shuffle, num_workers=4)
    else:
        raise NotImplementedError

    return dataloader
