## 实验七   ResNet残差网络     田鑫 202410315035
### 一、实验目的
本次实验基于ResNet-18官方网络架构及其预训练权重，以MNIST数据集为分类任务构建分类模型。实验通过加载预训练的ResNet-18模型，旨在加深对残差网络结构特点及迁移学习基本原理的理解。
### 二、实验内容
2.1 导入相关依赖库

首先导入 PyTorch、Torchvision、NumPy、Matplotlib、Seaborn 和 Scikit-learn 等实验所需的库。

主要功能如下：

PyTorch：构建神经网络并完成模型训练。

Torchvision：加载 MNIST 数据集和 ResNet-18 网络。

NumPy：完成数据索引及随机抽样。

Matplotlib：绘制训练结果曲线。

Seaborn：绘制混淆矩阵。

Scikit-learn：计算分类混淆矩阵。
<img width="1206" height="458" alt="image" src="https://github.com/user-attachments/assets/39c52b67-2820-4281-9df1-e0a8b8862bf8" />


2.2 设置实验参数
<img width="1190" height="630" alt="image" src="https://github.com/user-attachments/assets/b76806b6-0b62-4547-bbe3-d6d3081f5921" />


2.3 加载和预处理数据集

通过 Torchvision 中的 datasets.MNIST 加载数据集。

核心代码：

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_full = datasets.MNIST(
    root='data',
    train=True,
    download=True,
    transform=transform
)

test_full = datasets.MNIST(
    root='data',
    train=False,
    download=True,
    transform=transform
)

通过 DataLoader 将数据集划分为多个批次，训练数据采用随机打乱方式，测试数据保持原有顺序。
<img width="1158" height="1242" alt="image" src="https://github.com/user-attachments/assets/a23c85ff-ccdf-4163-bfc6-a3b402345ad5" />


2.4 构建 ResNet-18 网络

本实验使用 Torchvision 提供的 ResNet-18 模型。

预训练模型的构建方式：

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

in_features = model.fc.in_features
model.fc = nn.Linear(in_features, 10)

无预训练权重模型的构建方式：

model = models.resnet18(weights=None)

in_features = model.fc.in_features
model.fc = nn.Linear(in_features, 10)

其中，model.fc 是网络最后的全连接分类层。

原始 ResNet-18 输出 1000 个类别，本实验将其替换为 10 个输出节点，以适应 MNIST 数据集的分类任务。
<img width="1406" height="1416" alt="image" src="https://github.com/user-attachments/assets/16216e2e-4f98-4d06-841a-1b2d3f1cd8d5" />


2.5 设置损失函数和优化器

本实验采用交叉熵损失函数：

criterion = nn.CrossEntropyLoss()

优化器使用 Adam：

optimizer = optim.Adam(
    model.parameters(),
    lr=learning_rate
)

两种模型分别采用以下学习率：

预训练模型：0.0001。

无预训练权重模型：0.001。

通过 Adam 优化器不断调整网络参数，使模型预测结果逐渐接近真实标签。

2.6 模型训练

模型训练主要包括以下步骤：

将模型设置为训练模式。

从 DataLoader 中获取一批训练图像及对应标签。

将图像和标签移动到指定计算设备。

清空上一轮计算得到的梯度。

将图像输入 ResNet-18 网络，获得预测结果。

使用交叉熵损失函数计算预测误差。

调用 loss.backward() 进行反向传播。

调用 optimizer.step() 更新模型参数。

统计训练损失和分类准确率。

每轮训练完成后，在测试集上进行模型评价。

核心代码：

for epoch in range(EPOCHS):

    model.train()

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()
<img width="920" height="840" alt="image" src="https://github.com/user-attachments/assets/17c11b23-3297-4089-9475-4c9f826a0c13" />

2.7 模型测试

训练完成后，将模型切换为评估模式：

model.eval()

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

使用 torch.no_grad() 关闭梯度计算，减少测试阶段的内存消耗。
<img width="1134" height="1302" alt="image" src="https://github.com/user-attachments/assets/9ceb2b77-7c5c-4653-b000-b964a797fcfe" />

通过比较预测标签与真实标签，统计模型的分类准确率和损失值。
<img width="732" height="478" alt="image" src="https://github.com/user-attachments/assets/601d24b7-5608-4f7e-a3ea-6d0687b0d86b" />


2.8 绘制训练损失与准确率曲线

为了观察模型在训练过程中的变化情况，分别记录每轮训练和测试的损失值、准确率。

绘制两组曲线：
训练集与测试集的 Loss 曲线。

训练集与测试集的 Accuracy 曲线。
代码：<img width="1460" height="1164" alt="image" src="https://github.com/user-attachments/assets/64500921-2416-467f-b7b2-45c6c5ad5ba4" />

2.9 绘制混淆矩阵
<img width="1186" height="1150" alt="image" src="https://github.com/user-attachments/assets/6f57495d-9617-45a1-80cd-4e7d6d256d50" />

混淆矩阵的纵轴表示真实类别，横轴表示模型预测类别。

主对角线上的数值表示分类正确的样本数量，非对角线上的数值表示分类错误的样本数量。

2.10 预训练与非预训练模型对比

为了研究迁移学习对分类效果的影响，程序分别训练使用预训练权重和不使用预训练权重的 ResNet-18 模型。

两种模型均训练10轮，并记录每轮测试损失和测试准确率。

代码：<img width="1166" height="1362" alt="image" src="https://github.com/user-attachments/assets/26e12db1-ef5a-44b5-8374-498c4318a332" />
     <img width="1180" height="988" alt="image" src="https://github.com/user-attachments/assets/cbcf29be-5922-46c5-8bc8-c74605730173" />

生成数据对比：<img width="1208" height="476" alt="image" src="https://github.com/user-attachments/assets/f8da88f4-e7db-4587-a3c0-b4f561ec5db2" />
          
通过比较两条曲线，可以分析预训练权重对模型收敛速度、分类准确率和训练稳定性的影响。

### 三、实验结果与分析

3.1 训练损失与准确率分析

程序运行后生成训练损失与准确率曲线。
生成曲线：<img width="1332" height="518" alt="image" src="https://github.com/user-attachments/assets/b1543008-195a-44ee-86f7-4a71e34bc375" />
结果分析：

损失曲线用于反映模型预测结果与真实标签之间的差异。随着训练过程不断进行，如果损失值整体呈下降趋势，说明模型逐渐学习到了数据中的分类特征。

准确率曲线用于反映模型正确分类样本的比例。如果准确率逐渐上升，说明模型的分类能力得到改善。

通过比较训练集和测试集的曲线，可以进一步判断模型的泛化能力。如果训练准确率持续提高，而测试准确率明显停滞或下降，则可能存在过拟合问题。

3.2 混淆矩阵分析
运行结果：<img width="1236" height="976" alt="image" src="https://github.com/user-attachments/assets/6a12a7d1-5a77-479f-bc94-d05e15c564d5" />
结果分析：

混淆矩阵能够直观展示模型对10种手写数字的分类情况。

矩阵主对角线上的数值越大，说明相应类别的分类正确样本越多。

非对角线上的数值反映模型将某一数字误判为其他数字的情况。

通过分析这些数值，可以找出模型分类效果较好的类别，以及容易产生混淆的数字类别。

3.3 迁移学习对比分析

结果分析：<img width="1296" height="468" alt="image" src="https://github.com/user-attachments/assets/aaf2fb04-2c38-4a4f-ab1c-470637504836" />


本实验分别采用 ImageNet 预训练权重和随机初始化方式构建 ResNet-18 网络。

预训练模型能够利用已有的特征提取能力，在新的分类任务中继续调整网络参数。

随机初始化模型则需要从当前实验数据中重新学习特征表示。

通过观察测试损失和测试准确率的变化，可以分析迁移学习是否能够帮助模型更快地获得较好的分类效果。

需要注意的是，两组实验的学习率分别为 0.0001 和 0.001，因此对比结果不仅受到初始化方式影响，也与学习率设置有关。

## 四、实验总结

通过本次 ResNet-18 残差神经网络图像分类实验，我对深度学习模型的构建、训练和测试流程有了更加系统的认识。

实验过程中，首先使用 Torchvision 加载 MNIST 手写数字数据集，并根据 ResNet-18 的输入要求完成图像尺寸调整、通道转换和归一化处理。随后构建 ResNet-18 网络，将原始分类层替换为适用于10类数字识别的全连接层，并利用交叉熵损失函数和 Adam 优化器完成模型训练。

在模型评价阶段，通过记录训练损失、测试损失和分类准确率，绘制模型性能变化曲线，并使用混淆矩阵分析不同类别的分类情况。同时，通过设置预训练和随机初始化两种模型，进一步理解了迁移学习在图像分类任务中的应用方式。

本次实验不仅加深了我对残差连接原理的理解，也让我熟悉了 PyTorch 中模型定义、数据加载、反向传播、参数更新和模型评估等关键操作。

实验仍存在一定局限性。例如，为减少训练时间，本实验采用了部分数据进行训练；同时，预训练模型与随机初始化模型采用了不同的学习率，因此对比结果还可以进一步完善。后续可以通过增加训练数据、调整学习率、引入学习率调度器以及增加数据增强等方式，提高实验的完整性和模型性能。

总体而言，本次实验达到了理解 ResNet-18 网络结构、掌握图像分类基本流程以及分析迁移学习效果的目的。

