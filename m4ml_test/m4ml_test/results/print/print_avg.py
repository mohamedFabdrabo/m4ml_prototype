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

def moving_average(data, window_size=5):
    """Calculates a simple moving average to smooth out volatility."""
    return [sum(data[max(0, i - window_size + 1):i + 1]) / min(i + 1, window_size) for i in range(len(data))]

def plot_comparison(run1_data, run2_data, label1="Run 1", label2="Run 2"):
    """Plots Accuracy vs. Time/Rounds with smoothing, target lines, and threshold annotations."""
    ep1, _, acc1, time1 = run1_data
    ep2, _, acc2, time2 = run2_data

    fig, ax1 = plt.subplots(figsize=(12, 7))

    # --- 1. Calculate Smoothed Trends ---
    window = 5
    smooth_acc1 = moving_average(acc1, window_size=window)
    smooth_acc2 = moving_average(acc2, window_size=window)

    # --- 2. Plot Raw Data (Faint / High Transparency) ---
    # ax1.plot(time1, acc1, color='tab:blue', alpha=0.22, linestyle='-', linewidth=1.5)
    # ax1.plot(time2, acc2, color='tab:cyan', alpha=0.25, linestyle='-', linewidth=1.5)

    # --- 3. Plot Smoothed Moving Averages (Bold) ---
    line1, = ax1.plot(time1, smooth_acc1, color='tab:blue', linewidth=2.5, label=f'{label1} ({window}-Round Avg)')
    line2, = ax1.plot(time2, smooth_acc2, color='tab:cyan', linewidth=2.5, label=f'{label2} ({window}-Round Avg)')

    # --- 4. Add Target Threshold Line ---
    target_accuracy = 0.80
    ax1.axhline(y=target_accuracy, color='tab:red', linestyle='--', linewidth=1.5, label=f'Target ({int(target_accuracy*100)}%)')

    # --- 5. Automatic "Time-to-Threshold" Annotation ---
    # We find the first index where the smoothed line crosses the target
    for run_name, smooth_acc, time_data, ep_data, color in [(label1, smooth_acc1, time1, ep1, 'darkblue'),
                                                            (label2, smooth_acc2, time2, ep2, 'darkcyan')]:
        for idx, acc in enumerate(smooth_acc):
            if acc >= target_accuracy:
                time_reached = time_data[idx]
                round_reached = ep_data[idx]

                # Draw subtle vertical marker down to the time axis
                ax1.vlines(x=time_reached, ymin=0.15, ymax=target_accuracy, color=color, linestyle=':', alpha=0.5)

                # Annotate the crossing point uniquely for each run
                offset = 60 if run_name == label1 else -120  # offset labels so they don't overlap
                ax1.annotate(
                    f'{run_name} Target Reached\nRound {round_reached} ({int(time_reached)}s)',
                    xy=(time_reached, target_accuracy),
                    xytext=(time_reached + offset, target_accuracy - 0.15),
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, alpha=0.8),
                    arrowprops=dict(arrowstyle="->", color=color, connectionstyle="arc3,rad=.2"),
                    fontsize=9, color='black'
                )
                break  # Stop at the very first crossing

    # --- Formatting Labels and Canvas ---
    ax1.set_xlabel('Time Elapsed (seconds)', color='black', fontsize=11)
    ax1.set_ylabel('Accuracy', fontsize=11)
    ax1.set_title('Time-to-Accuracy Convergence Comparison', fontsize=14, pad=20)
    ax1.set_ylim(0.15, 0.95) # Keeps padding looking clean with annotations
    ax1.grid(True, alpha=0.3)

    # --- Secondary Axis: Training Rounds (Top X-axis) ---
    ax2 = ax1.twiny()
    ax2.set_xlim(ax1.get_xlim())

    num_ticks = 6
    round_ticks = [int(x) for x in range(min(ep1), max(ep1) + 1, max(ep1) // (num_ticks - 1))]
    time_ticks = [time1[ep1.index(r)] for r in round_ticks if r in ep1]

    ax2.set_xticks(time_ticks)
    ax2.set_xticklabels(round_ticks)
    ax2.set_xlabel('Training Round', color='black', fontsize=11, labelpad=10)

    # Clean Combined Legend placement
    ax1.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='none')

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
