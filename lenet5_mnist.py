"""
LeNet-5 Implementation on MNIST Dataset
=========================================
This script implements the classic LeNet-5 CNN architecture for MNIST handwritten digit classification.

Architecture:
- Input: 32x32x1 (padded from 28x28)
- Conv1: 6 filters, 5x5 kernel, ReLU activation
- AvgPool1: 2x2 pool, stride 2
- Conv2: 16 filters, 5x5 kernel, ReLU activation
- AvgPool2: 2x2 pool, stride 2
- Conv3: 120 filters, 5x5 kernel, ReLU activation
- Flatten
- Dense1: 84 units, ReLU activation
- Dense2 (Output): 10 units, Softmax activation

Author: Deep Learning Assignment
Date: 2026
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import os

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class LeNet5(nn.Module):
    """
    LeNet-5 Architecture Implementation

    Original LeNet-5 was designed for 32x32 input images.
    Since MNIST images are 28x28, we pad them to 32x32.
    """

    def __init__(self):
        super(LeNet5, self).__init__()

        # Feature extraction layers
        self.features = nn.Sequential(
            # Convolutional Layer 1: 1 input channel -> 6 output channels, 5x5 kernel
            nn.Conv2d(in_channels=1, out_channels=6,
                      kernel_size=5, stride=1, padding=0),
            nn.ReLU(),
            # Average Pooling Layer 1: 2x2 pool, stride 2
            nn.AvgPool2d(kernel_size=2, stride=2),

            # Convolutional Layer 2: 6 input channels -> 16 output channels, 5x5 kernel
            nn.Conv2d(in_channels=6, out_channels=16,
                      kernel_size=5, stride=1, padding=0),
            nn.ReLU(),
            # Average Pooling Layer 2: 2x2 pool, stride 2
            nn.AvgPool2d(kernel_size=2, stride=2),

            # Convolutional Layer 3: 16 input channels -> 120 output channels, 5x5 kernel
            nn.Conv2d(in_channels=16, out_channels=120,
                      kernel_size=5, stride=1, padding=0),
            nn.ReLU()
        )

        # Classification layers
        self.classifier = nn.Sequential(
            # Dense Layer 1: 120 -> 84
            nn.Linear(120, 84),
            nn.ReLU(),
            # Dense Layer 2 (Output): 84 -> 10
            nn.Linear(84, 10)
        )

    def forward(self, x):
        # Feature extraction
        x = self.features(x)

        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)

        # Classification
        x = self.classifier(x)

        return x


class PadTo32:
    """Transform class to pad images from 28x28 to 32x32"""

    def __call__(self, images):
        return torch.nn.functional.pad(images, (2, 2, 2, 2), mode='constant', value=0)


def get_data_loaders(batch_size=64):
    """
    Create data loaders for MNIST dataset with padding transformation
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        PadTo32()
    ])

    print("Loading MNIST dataset...")
    train_dataset = datasets.MNIST(
        root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    return train_loader, test_loader


def train_model(model, train_loader, criterion, optimizer, epoch, device):
    """Train the model for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

    avg_loss = running_loss / len(train_loader)
    accuracy = 100. * correct / total
    print(
        f'Epoch {epoch+1}: Loss = {avg_loss:.4f}, Training Accuracy = {accuracy:.2f}%')
    return avg_loss, accuracy


def evaluate_model(model, test_loader, criterion, device):
    """Evaluate the model on test dataset"""
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            test_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / total
    print(
        f'Test Results: Loss = {avg_loss:.4f}, Test Accuracy = {accuracy:.2f}%')
    return avg_loss, accuracy


def plot_training_history(train_losses, train_accs, test_acc):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(train_losses, 'b-', label='Training Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training Loss Over Epochs', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(train_accs, 'g-', label='Training Accuracy', linewidth=2)
    axes[1].axhline(y=test_acc, color='r', linestyle='--',
                    label=f'Test Accuracy ({test_acc:.2f}%)', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Accuracy Over Epochs', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lenet5_training_history.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Training history plot saved as 'lenet5_training_history.png'")


def main():
    print("="*60)
    print("LeNet-5 on MNIST Dataset")
    print("="*60)

    # Hyperparameters
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 10

    os.makedirs('results', exist_ok=True)

    print("\nInitializing LeNet-5 model...")
    model = LeNet5().to(device)
    print(f"Model architecture:\n{model}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel()
                           for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print("\n" + "="*60)
    train_loader, test_loader = get_data_loaders(batch_size=BATCH_SIZE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\n" + "="*60)
    print("Starting Training...")
    print("="*60)

    train_losses = []
    train_accs = []
    best_test_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print("-" * 40)

        train_loss, train_acc = train_model(
            model, train_loader, criterion, optimizer, epoch, device)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        test_loss, test_acc = evaluate_model(
            model, test_loader, criterion, device)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_accuracy': test_acc,
            }, 'results/best_lenet5_model.pth')
            print(f"✓ Best model saved with accuracy: {test_acc:.2f}%")

    print("\n" + "="*60)
    print("Final Evaluation")
    print("="*60)

    checkpoint = torch.load('results/best_lenet5_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    final_test_loss, final_test_acc = evaluate_model(
        model, test_loader, criterion, device)

    print(f"\n{'='*60}")
    print(f"FINAL TEST ACCURACY: {final_test_acc:.2f}%")
    print(f"{'='*60}")

    print("\nGenerating training plots...")
    plot_training_history(train_losses, train_accs, final_test_acc)

    results_summary = f"""
LeNet-5 on MNIST - Results Summary
===================================
Architecture: LeNet-5 (3 Conv, 2 AvgPool, 2 Dense layers)
Input Size: 32x32 (padded from 28x28)
Training Epochs: {NUM_EPOCHS}
Batch Size: {BATCH_SIZE}
Learning Rate: {LEARNING_RATE}
Optimizer: Adam
Loss Function: CrossEntropyLoss

Training Results:
- Final Training Loss: {train_losses[-1]:.4f}
- Final Training Accuracy: {train_accs[-1]:.2f}%
- Final Test Accuracy: {final_test_acc:.2f}%
- Best Test Accuracy: {best_test_acc:.2f}%

Model Parameters: {total_params:,}
    """

    with open('results/results_summary.txt', 'w') as f:
        f.write(results_summary)

    print(f"\n{'='*60}")
    print(f"ASSIGNMENT COMPLETE - Test Accuracy: {final_test_acc:.2f}%")
    print(f"{'='*60}")

    return final_test_acc


if __name__ == '__main__':
    test_accuracy = main()
