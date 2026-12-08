import torch
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2


def split_dataset(root, seed):
    """
    Split the dataset into training, validation, and testing sets, stratified by category.
    """

    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    dataset = ImageFolder(root, transform=transform)

    # Split the dataset into training, validation, and testing sets, stratified by category.
    indices = list(range(len(dataset)))
    held_out_fraction = 0.2
    train_indices, held_out_indices = train_test_split(
        indices,
        test_size=held_out_fraction,
        stratify=dataset.targets,
        random_state=seed,
    )

    val_indices, test_indices = train_test_split(
        held_out_indices,
        test_size=0.5,
        stratify=[dataset.targets[i] for i in held_out_indices],
        random_state=seed,
    )

    split_indices = {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
    }

    return dataset, split_indices


def plot_split_counts(dataset, split_indices):
    import matplotlib.pyplot as plt

    # Count the number of images in each category for each split
    counts = {}
    for split, indices in split_indices.items():
        split_counts = {}
        for i in indices:
            label = dataset.targets[i]
            category = dataset.classes[label]
            split_counts[category] = split_counts.get(category, 0) + 1
            split_counts["total"] = split_counts.get("total", 0) + 1
        counts[split] = split_counts

    splits = list(split_indices.keys())
    split_names = ["Training", "Validation", "Testing"]
    colors = ["tab:blue", "tab:orange", "tab:green"]

    # Plot total image counts for each split
    total_counts = [counts[split]["total"] for split in splits]
    fig, ax = plt.subplots(figsize=(4, 4))
    bars = ax.bar(splits, total_counts, color=colors)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set(
        xlabel="Dataset Split",
        ylabel="Total Image Count",
        title="Total Image Counts in Each Dataset Split",
    )
    ax.margins(y=0.15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    plt.show()

    # Plot the category counts in training, validation, and testing splits
    x = list(range(len(dataset.classes)))
    fig, ax = plt.subplots(figsize=(5, 5))
    for offset, split, name, color in zip((-1, 0, 1), splits, split_names, colors):
        values = [counts[split].get(category, 0) for category in dataset.classes]
        positions = [position + offset * 0.25 for position in x]
        bars = ax.bar(positions, values, width=0.25, label=name, color=color)
        ax.bar_label(bars, padding=3, fontsize=9)

    ax.set_xticks(x, dataset.classes)
    ax.set(
        xlabel="Category",
        ylabel="Image count",
        title="Category Counts in Each Dataset Split",
    )
    ax.margins(y=0.15)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    plt.show()


# Example usage; runs only when this file is executed directly.
if __name__ == "__main__":
    images, split_counts = split_dataset(
        "../sysu-shape-dataset-processed/edge/32x32", seed=42
    )
    plot_split_counts(images, split_counts)
