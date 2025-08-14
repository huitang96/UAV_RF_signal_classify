import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from data_process import load_h5_to_dict, merge_data_dict
from pre_check import check_cuda_availability

def split_data(data):
    total_samples = data['y'].shape[0]
    indices = list(range(total_samples))

    rest_idx, small_idx = train_test_split(indices, test_size=0.05, random_state=12, stratify=data['y'])
    small_data = {key: val[small_idx] for key, val in data.items()}
    train_idx, test_idx = train_test_split(rest_idx, test_size=0.2, random_state=12, stratify=data['y'][rest_idx])
    train_data = {key: val[train_idx] for key, val in data.items()}
    test_data = {key: val[test_idx] for key, val in data.items()}
    return small_data, train_data, test_data

class EnhancedDroneCNN(nn.Module):
    def __init__(self, num_classes, input_channels=2):
        super(EnhancedDroneCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

def hyperparameter_search(small_data, param_grid):
    best_config = None
    best_val_loss = float('inf')
    # 将 NumPy 数组转换为 PyTorch 张量
    inputs = torch.from_numpy(small_data['x_spec'])
    labels = torch.from_numpy(small_data['y']).long()
    dataset = TensorDataset(inputs, labels)
    train_ds, val_ds = train_test_split(dataset)
    for lr in param_grid['lr']:
        for batch_size in param_grid['batch_size']:
            for dropout in param_grid['dropout']:
                print(f"测试中: lr={lr}, batch={batch_size}, dropout={dropout}")
                model = EnhancedDroneCNN(
                    num_classes=len(torch.unique(labels)),
                    input_channels=inputs.shape[1]
                ).to('cuda' if torch.cuda.is_available() else 'cpu')
                # 动态修改dropout
                model.classifier[2] = nn.Dropout(dropout)
                val_loss = train_one_model(
                    model, train_ds, val_ds,
                    lr=lr, batch_size=batch_size,
                    num_epochs=5  # 快速训练用于评估
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_config = {'lr': lr, 'batch_size': batch_size, 'dropout': dropout}
    print(f"\n最佳配置: {best_config}，验证损失 {best_val_loss:.4f}")
    return best_config

def train_one_model(model, train_ds, val_ds, lr, batch_size, num_epochs=5):
    model.to(device)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(num_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            val_loss += criterion(model(xb), yb).item()
    return val_loss / len(val_loader)

def train_final_model(train_data, test_data, best_config):
    inputs = torch.from_numpy(train_data['x_spec'])
    labels = torch.from_numpy(train_data['y'])
    test_inputs = torch.from_numpy(test_data['x_spec'])
    test_labels = torch.from_numpy(test_data['y'])
    train_loader = DataLoader(TensorDataset(inputs, labels), batch_size=best_config['batch_size'], shuffle=True)
    test_loader = DataLoader(TensorDataset(test_inputs, test_labels), batch_size=best_config['batch_size'])
    model = EnhancedDroneCNN(num_classes=len(torch.unique(labels)), input_channels=inputs.shape[1])
    model.classifier[2] = nn.Dropout(best_config['dropout'])
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=best_config['lr'])
    for epoch in range(20):
        model.train()
        train_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                test_loss += criterion(model(xb), yb).item()
        print(
            f"Epoch {epoch + 1}: 训练损失={train_loss / len(train_loader):.4f}, 测试损失={test_loss / len(test_loader):.4f}")

    # 保存模型
    torch.save({
        'model_state': model.state_dict(),
        'config': best_config,
        'classes': torch.unique(labels).tolist()
    }, 'drone_classifier.pth')

def evaluate_final_model(data_raw):
    checkpoint = torch.load('drone_classifier.pth', map_location='cpu')
    config = checkpoint['config']
    num_classes = len(checkpoint['classes'])
    model = EnhancedDroneCNN(num_classes=num_classes, input_channels=2)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    X = torch.from_numpy(data_raw['x_spec'])
    y = torch.from_numpy(data_raw['y'])

    test_loader = DataLoader(TensorDataset(X, y), batch_size=64)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            preds = torch.argmax(model(xb), dim=1)
            all_preds.extend(preds.numpy())
            all_labels.extend(yb.numpy())
    f1 = f1_score(all_labels, all_preds, average='macro')
    print(f"\nF1分数 (macro): {f1:.4f}")
    print(torch.bincount(y))

if __name__ == '__main__':
    device = check_cuda_availability()
    file_path = r"D:\xxx\balanced_dataset.h5"
    data = load_h5_to_dict(file_path)  # 现在得到的是包含所有数据的字典
    merged_result = merge_data_dict(data) # 合并为一个字典
    small_data, train_data, test_data = split_data(merged_result)
    print(f"小数据集: {small_data['y'].shape[0]}")

    param_grid = {'lr': [1e-4, 5e-4],'batch_size': [16, 32],'dropout': [0.3, 0.5]}
    best_config = hyperparameter_search(small_data, param_grid)
    train_final_model(train_data, test_data, best_config)

    evaluate_final_model(test_data)