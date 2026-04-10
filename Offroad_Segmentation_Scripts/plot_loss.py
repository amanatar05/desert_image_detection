import matplotlib.pyplot as plt
import os
import re

def plot_training_results(stats_file):
    if not os.path.exists(stats_file):
        print(f"Error: {stats_file} not found.")
        return

    epochs = []
    train_loss = []
    val_loss = []
    train_iou = []
    val_iou = []

    # Read the file and extract data
    with open(stats_file, 'r') as f:
        reading_history = False
        for line in f:
            if "Per-Epoch History:" in line:
                reading_history = True
                continue
            if reading_history and re.match(r'^\d+', line.strip()):
                parts = line.split()
                if len(parts) >= 5:
                    epochs.append(int(parts[0]))
                    train_loss.append(float(parts[1]))
                    val_loss.append(float(parts[2]))
                    train_iou.append(float(parts[3]))
                    val_iou.append(float(parts[4]))

    if not epochs:
        print("No historical data found in the file.")
        return

    # Create the plot
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Plot Loss
    ax1.plot(epochs, train_loss, 'o-', color='#4f46e5', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_loss, 'o-', color='#ec4899', label='Val Loss', linewidth=2)
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold', pad=20)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend()
    ax1.grid(alpha=0.2)

    # Plot IoU
    ax2.plot(epochs, train_iou, 'o-', color='#10b981', label='Train IoU', linewidth=2)
    ax2.plot(epochs, val_iou, 'o-', color='#f59e0b', label='Val IoU', linewidth=2)
    ax2.set_title('Mean IoU Accuracy', fontsize=14, fontweight='bold', pad=20)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('IoU Score', fontsize=12)
    ax2.legend()
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(stats_file), 'loss_curve_latest.png')
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    print(f"Successfully generated loss curve: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    stats_path = os.path.join(os.path.dirname(__file__), 'train_stats', 'evaluation_metrics.txt')
    plot_training_results(stats_path)
