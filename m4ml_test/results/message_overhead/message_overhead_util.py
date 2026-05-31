import io
import re
import matplotlib.pyplot as plt
import pandas as pd


def load_and_clean_prometheus_csv(csv_data_or_path):
    """Loads a Grafana/Prometheus exported CSV, strips data units (e.g.,

    'MiB'), and returns a cleaned DataFrame.
    """
    # Read the CSV. skiprows=0 keeps the header row.
    # If reading from physical files, replace with: pd.read_csv(csv_data_or_path)
    if isinstance(csv_data_or_path, str) and not csv_data_or_path.startswith(
        "Time"
    ):
        df = pd.read_csv(csv_data_or_path)
    else:
        df = pd.read_csv(io.StringIO(csv_data_or_path.strip()))

    # 1. Clean the column names (the metric column name is long and complex)
    df.columns = [col.strip() for col in df.columns]
    time_col = df.columns[0]
    metric_col = df.columns[1]

    # 2. Convert 'Time' column to actual datetime objects
    df[time_col] = pd.to_datetime(df[time_col])

    # 3. Clean the metric values (Extract numeric parts, drop 'MiB', 'KiB', etc.)
    # This regex catches integers or floats and safely ignores the string units
    def parse_value_to_mib(val):
        if pd.isna(val):
            return 0.0
        val_str = str(val).strip()
        match = re.search(r"([0-9\.]+)\s*([a-zA-Z]*)", val_str)
        if match:
            num = float(match.group(1))
            unit = match.group(2).lower()

            # Optional: Normalize everything to MiB if your file mixes units
            if unit == "gib":
                return num * 1024
            elif unit == "kib":
                return num / 1024
            elif unit == "b":
                return num / (1024 * 1024)
            return num  # Default assumes it's already MiB
        return 0.0

    df["Value_MiB"] = df[metric_col].apply(parse_value_to_mib)

    # Return just the cleaned Timestamp and Value columns
    return df[[time_col, "Value_MiB"]].rename(columns={time_col: "Time"})


# --- SAMPLE DATA BLOCK ---
# (Replace these strings with the actual paths to your files, e.g., 'transmit.csv')
flower_transmit ="./flower.csv" 
m4ml_receive ="./m4ml.csv"

df_transmit = load_and_clean_prometheus_csv(flower_transmit)
df_receive_2 = load_and_clean_prometheus_csv(m4ml_receive)

# Set up the visualization plot
plt.figure(figsize=(10, 6))
plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")

plt.plot(
    df_transmit["Time"],
    df_transmit["Value_MiB"],
    label="Flower",
    color="#1f77b4",
    linewidth=2,
)

plt.plot(
    df_receive_2["Time"],
    df_receive_2["Value_MiB"],
    label="M4ML",
    color="#ff7f0e",
    linewidth=2,
)

# Customize the chart labels and appearance
plt.title(
    "Toxiproxy Network Traffic Analysis",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
plt.xlabel("Timestamp", fontsize=12)
plt.ylabel("Data Volume (MiB)", fontsize=12)

# Rotate time labels for better readability
plt.xticks(rotation=34)

# Display legend and grid lines
plt.legend(fontsize=11, loc="upper left")
plt.tight_layout()

# Show the visualization window
plt.show()
