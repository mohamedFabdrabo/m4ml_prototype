import sys
import re
import ast
import os
import matplotlib.pyplot as plt

def parse_logs(file_path):
    """Parses a single log file and extracts training metrics."""
    epochs = []
    losses = []
    accuracies = []
    times = []

    # Regular expression pattern to capture everything inside the tuple
    pattern = r"fit progress:\s*(\(.*\))"

    if not os.path.exists(file_path):
        print(f"Error: The file '{file_path}' does not exist.")
        sys.exit(1)

    with open(file_path, 'r') as f:
        for line in f:
            match = re.search(pattern, line)
            if match:
                tuple_str = match.group(1)
                try:
                    # Safely convert string representation of tuple to real Python tuple
                    epoch, loss, metrics, time_elapsed = ast.literal_eval(tuple_str)

                    epochs.append(epoch)
                    losses.append(loss)
                    accuracies.append(metrics.get('accuracy', 0))
                    times.append(time_elapsed)
                except (ValueError, SyntaxError) as e:
                    print(f"Skipping malformed line in {file_path}: {line.strip()} ({e})")

    return epochs, losses, accuracies, times

def plot_comparison(run1_data, run2_data, label1="Run 1", label2="Run 2"):
    """Plots metrics from two different log files on the same graphs for comparison."""
    ep1, loss1, acc1, time1 = run1_data
    ep2, loss2, acc2, time2 = run2_data

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # --- Subplot 1: Loss Comparison ---
    ax1.plot(ep1, loss1, color='tab:red', linewidth=2, label=f'{label1} Loss')
    ax1.plot(ep2, loss2, color='tab:orange', linewidth=2, label=f'{label2} Loss')
    ax1.set_xlabel('Training Round')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Comparison')
    ax1.grid(True, alpha=0.6)
    ax1.legend()

    # --- Subplot 2: Accuracy Comparison ---
    ax2.plot(ep1, acc1, color='tab:blue',  linewidth=2, label=f'{label1} Accuracy')
    ax2.plot(ep2, acc2, color='tab:cyan',  linewidth=2,  label=f'{label2} Accuracy')
    ax2.set_xlabel('Training Round')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy Comparison')
    ax2.grid(True,  alpha=0.6)
    ax2.legend()

    # --- Subplot 3: Time Elapsed Comparison ---
    ax3.plot(ep1, time1, color='tab:green', linewidth=2, label=f'{label1} Time')
    ax3.plot(ep2, time2, color='tab:olive',  linewidth=2, label=f'{label2} Time')
    ax3.set_xlabel('Training Round')
    ax3.set_ylabel('Time Elapsed (seconds)')
    ax3.set_title('Time Progress Comparison')
    ax3.grid(True, alpha=0.6)
    ax3.legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Ensure the user provided exactly two file paths
    if len(sys.argv) != 3:
        print("Usage: python script.py <path_to_log1> <path_to_log2>")
        print("Example: python script.py baseline_train.log experiment_train.log")
        sys.exit(1)

    file1_path = sys.argv[1]
    file2_path = sys.argv[2]

    print(f"Parsing File 1: {file1_path}...")
    run1 = parse_logs(file1_path)

    print(f"Parsing File 2: {file2_path}...")
    run2 = parse_logs(file2_path)

    # Generate labels based on the filenames (without extensions) for cleaner legends
    label1 = os.path.splitext(os.path.basename(file1_path))[0]
    label2 = os.path.splitext(os.path.basename(file2_path))[0]

    if run1[0] and run2[0]:
        print("Generating comparison plots...")
        plot_comparison(run1, run2, label1, label2)
    else:
        print("Error: One or both files yielded no valid 'fit progress' data.")
