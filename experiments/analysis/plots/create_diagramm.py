import sys

import csv
import os
import matplotlib.pyplot as plt

def parse_csv(file_path):
    """Parses a CSV file, extracts metadata from top comment lines, and collects metrics."""
    rounds = []
    losses = []
    accuracies = []
    times = []

    metadata = {
        'type': 'unknown',
        'clients': 'N/A',
        'mu': 'N/A',
        'staggerers': 'N/A',
        'dataset': 'N/A'
    }

    if not os.path.exists(file_path):
        print(f"Error: The file '{file_path}' does not exist.")
        sys.exit(1)

    with open(file_path, 'r', newline='') as f:
        lines = f.readlines()

    csv_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith('#'):
            content = stripped[1:].strip()
            if ':' in content:
                key, val = content.split(':', 1)
            elif '=' in content:
                key, val = content.split('=', 1)
            else:
                continue

            key_clean = key.strip().lower()
            val_clean = val.strip()

            if 'type' in key_clean:
                metadata['type'] = val_clean
            elif 'client' in key_clean or 'amount' in key_clean:
                metadata['clients'] = val_clean
            elif 'mu' in key_clean:
                metadata['mu'] = val_clean
            elif 'stagger' in key_clean or '%' in key_clean:
                metadata['staggerers'] = val_clean
            elif 'dataset' in key_clean:
                metadata['dataset'] = val_clean
        else:
            csv_lines.append(line)

    if csv_lines:
        reader = csv.DictReader(csv_lines, skipinitialspace=True)
        for row_idx, row in enumerate(reader, start=1):
            try:
                rounds.append(int(row['rounds']))
                losses.append(float(row['training loss']))
                accuracies.append(float(row['training accuracy']))
                times.append(float(row['time']))
            except (ValueError, KeyError) as e:
                print(f"Skipping malformed row {row_idx} in {file_path}: {e}")

    if all(v == 'N/A' or v == 'unknown' for v in metadata.values()):
        label = os.path.splitext(os.path.basename(file_path))[0]
    else:
        label = (
            f"[{metadata['type'].upper()}] "
            f"Clients: {metadata['clients']} | "
            f"μ: {metadata['mu']} | "
            f"Staggerers: {metadata['staggerers']}% | "
            f"Dataset: {metadata['dataset']}"
        )

    return rounds, losses, accuracies, times, label

def find_stalemate_point(rounds, accuracies, times, window=5, threshold=0.001):
    """Detects where accuracy plateaus."""
    if len(accuracies) < window:
        return rounds[-1], accuracies[-1], times[-1]

    for i in range(window, len(accuracies)):
        improvement = accuracies[i] - accuracies[i - window]
        if improvement < threshold:
            return rounds[i], accuracies[i], times[i]

    return rounds[-1], accuracies[-1], times[-1]

def plot_comparison(all_runs_data, output_filename="comparison_plot.png"):
    """Plots Loss and Accuracy, positions a enlarged unified legend at the bottom outside the plot."""
    # Increased vertical size from 6.5 to 7.5 to give the legend plenty of breathing room at the bottom
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(18, 7.5))
    cmap = plt.get_cmap('tab10')

    max_rounds = 0
    max_time = 0
    lines_for_legend = []
    labels_for_legend = []

    for idx, run in enumerate(all_runs_data):
        label = run['label']
        rounds, losses, accuracies, times = run['data']
        color = cmap(idx % 10)

        max_rounds = max(max_rounds, max(rounds) if rounds else 0)
        max_time = max(max_time, max(times) if times else 0)

        # Plot structural round values
        line_loss, = ax_loss.plot(rounds, losses, color=color, linewidth=2)
        line_acc, = ax_acc.plot(rounds, accuracies, color=color, linewidth=2)

        # Store lines from one axes to construct a singular shared legend later
        lines_for_legend.append(line_acc)
        labels_for_legend.append(label)

        # Find and annotate Stalemate Point
        stale_rnd, stale_acc, stale_time = find_stalemate_point(rounds, accuracies, times)
        ax_acc.plot(stale_rnd, stale_acc, marker='*', markersize=12,
                    markeredgecolor='black', markerfacecolor=color, zorder=5)

        # Stagger text heights slightly to mitigate collision overlap profiles
        text_y_offset = -0.12 if idx % 2 == 0 else -0.24
        ax_acc.annotate(
            f"Stalemate:\nRnd {stale_rnd} | Acc: {stale_acc:.3f}\nTime: {stale_time:.1f}s",
            xy=(stale_rnd, stale_acc),
            xytext=(stale_rnd - (max_rounds * 0.25), stale_acc + text_y_offset),
            arrowprops=dict(arrowstyle="->", color=color, connectionstyle="arc3,rad=-0.1"),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.85),
            fontsize=8
        )

    # Align primary limits
    ax_loss.set_xlim(0, max_rounds)
    ax_acc.set_xlim(0, max_rounds)

    # Setup linear secondary time match mapping
    ax_loss_time = ax_loss.twiny()
    ax_acc_time = ax_acc.twiny()
    ax_loss_time.set_xlim(0, max_time)
    ax_acc_time.set_xlim(0, max_time)

    # Format Loss Plot
    ax_loss.set_xlabel('Training Round', fontweight='bold')
    ax_loss.set_ylabel('Loss')
    ax_loss.set_title('Loss Comparison', y=1.12, fontweight='bold')
    ax_loss.grid(True, alpha=0.3)
    ax_loss_time.set_xlabel('Time Elapsed in Seconds ', color='dimgray')

    # Format Accuracy Plot
    ax_acc.set_xlabel('Training Round', fontweight='bold')
    ax_acc.set_ylabel('Accuracy')
    ax_acc.set_title('Accuracy & Stalemate Comparison', y=1.12, fontweight='bold')
    ax_acc.grid(True, alpha=0.3)
    ax_acc_time.set_xlabel('Time Elapsed in Seconds', color='dimgray')

    # --- CRITICAL CHANGES: Outside Unified Extended Legend ---
    # Instead of individual legends per plot, we draw one massive legend centered underneath both plots.
    fig.legend(
        lines_for_legend,
        labels_for_legend,
        loc='lower center',          # Position anchor point
        bbox_to_anchor=(0.5, 0.02),  # Pull coordinates completely down below the plots
        ncol=1,                      # Stack rows cleanly (change to 2 if you have many runs)
        fontsize=11,                 # Larger, clean text readout size
        frameon=True,
        facecolor='whitesmoke',
        edgecolor='lightgray'
    )

    # Compress layout structure while preserving bottom spacing bounds specifically for our legend
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.22) # Push subplots upward so they don't overlay the bottom legend

    print(f"Saving plot visualization to: {output_filename}")
    plt.savefig(output_filename, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python script.py <path_to_csv1> <path_to_csv2> [path_to_csv3 ...]")
        sys.exit(1)

    file_paths = sys.argv[1:]
    all_runs = []

    for path in file_paths:
        print(f"Parsing File: {path}...")
        rounds, losses, accuracies, times, label = parse_csv(path)

        if rounds:
            all_runs.append({'label': label, 'data': (rounds, losses, accuracies, times)})
        else:
            print(f"Warning: '{path}' yielded no valid data. Skipping.")

    if len(all_runs) >= 2:
        plot_comparison(all_runs)
    else:
        print("Error: Need at least 2 files with valid data to plot comparisons.")
