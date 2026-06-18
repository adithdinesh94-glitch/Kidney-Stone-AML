"""
Analyze and visualize EWC continual learning results.

Generates:
- Accuracy matrix heatmap
- Learning curves
- Forgetting analysis
- Comparison table
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import os

# ==========================
# LOAD RESULTS
# ==========================

results_file = 'results/ewc_evaluation_results.json'

if not os.path.exists(results_file):
    print(f"❌ Results file not found: {results_file}")
    print("Please run evaluate_ewc_continual.py first")
    exit(1)

with open(results_file, 'r') as f:
    eval_results = json.load(f)

print("✅ Results loaded from", results_file)

# ==========================
# PREPARE DATA
# ==========================

task_order = ['FGSM', 'PGD', 'MIM', 'CW']

# Extract accuracy matrix (SNR values)
accuracy_matrix = np.zeros((len(task_order), len(task_order)))

for i, checkpoint_task in enumerate(task_order):
    if checkpoint_task not in eval_results['accuracy_matrix']:
        continue
    
    for j, eval_task in enumerate(task_order):
        if eval_task in eval_results['accuracy_matrix'][checkpoint_task]:
            accuracy_matrix[i, j] = eval_results['accuracy_matrix'][checkpoint_task][eval_task]['snr']

print("\n📊 Accuracy Matrix (SNR in dB):")
print(accuracy_matrix)

# ==========================
# VISUALIZATION 1: ACCURACY MATRIX HEATMAP
# ==========================

fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(
    accuracy_matrix,
    xticklabels=task_order,
    yticklabels=task_order,
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    cbar_kws={'label': 'SNR (dB)'},
    vmin=0,
    vmax=np.max(accuracy_matrix),
    ax=ax
)

ax.set_xlabel('Evaluated on Task', fontsize=12, fontweight='bold')
ax.set_ylabel('Model After Task', fontsize=12, fontweight='bold')
ax.set_title('EWC Continual Learning: Accuracy Matrix (SNR dB)', fontsize=14, fontweight='bold')

# Add diagonal highlight (diagonal elements = task on its own data)
for i in range(len(task_order)):
    rect = mpatches.Rectangle(
        (i, i), 1, 1,
        fill=False,
        edgecolor='blue',
        linewidth=3
    )
    ax.add_patch(rect)

plt.tight_layout()
plt.savefig('results/ewc_accuracy_matrix.png', dpi=300, bbox_inches='tight')
print("✅ Saved: results/ewc_accuracy_matrix.png")
plt.close()

# ==========================
# VISUALIZATION 2: DIAGONAL VS OFF-DIAGONAL
# ==========================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Diagonal (task on its own data)
diagonal_values = [accuracy_matrix[i, i] for i in range(len(task_order))]
ax1.bar(task_order, diagonal_values, color='steelblue', alpha=0.8)
ax1.set_ylabel('SNR (dB)', fontsize=11, fontweight='bold')
ax1.set_title('Task Performance on Its Own Data\n(Diagonal of Accuracy Matrix)', fontsize=12, fontweight='bold')
ax1.set_ylim([0, np.max(accuracy_matrix) * 1.1])

for i, v in enumerate(diagonal_values):
    ax1.text(i, v + 0.5, f'{v:.1f}', ha='center', va='bottom', fontweight='bold')

# Off-diagonal (generalization)
off_diagonal_all = []
for i in range(len(task_order)):
    for j in range(len(task_order)):
        if i != j:
            off_diagonal_all.append(accuracy_matrix[i, j])

ax2.hist(off_diagonal_all, bins=10, color='coral', alpha=0.8, edgecolor='black')
ax2.set_xlabel('SNR (dB)', fontsize=11, fontweight='bold')
ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax2.set_title('Generalization to Other Tasks\n(Off-Diagonal Elements)', fontsize=12, fontweight='bold')
ax2.axvline(np.mean(off_diagonal_all), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(off_diagonal_all):.2f}')
ax2.legend()

plt.tight_layout()
plt.savefig('results/ewc_diagonal_analysis.png', dpi=300, bbox_inches='tight')
print("✅ Saved: results/ewc_diagonal_analysis.png")
plt.close()

# ==========================
# VISUALIZATION 3: FORGETTING OVER TIME
# ==========================

fig, ax = plt.subplots(figsize=(12, 6))

# For each task, track how its performance changes after learning new tasks
for i, task in enumerate(task_order):
    snr_values = []
    checkpoint_labels = []
    
    for j, checkpoint_task in enumerate(task_order):
        if j >= i:  # Only include checkpoints after this task
            snr_values.append(accuracy_matrix[j, i])
            checkpoint_labels.append(checkpoint_task)
    
    if snr_values:
        ax.plot(
            checkpoint_labels,
            snr_values,
            marker='o',
            linewidth=2.5,
            markersize=8,
            label=f'Task {task}',
            alpha=0.8
        )

ax.set_xlabel('Model Checkpoint (After Learning Task)', fontsize=12, fontweight='bold')
ax.set_ylabel('SNR (dB)', fontsize=12, fontweight='bold')
ax.set_title('Catastrophic Forgetting Analysis\n(How task performance changes as new tasks are learned)', fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/ewc_forgetting_analysis.png', dpi=300, bbox_inches='tight')
print("✅ Saved: results/ewc_forgetting_analysis.png")
plt.close()

# ==========================
# VISUALIZATION 4: MULTI-TASK ROBUSTNESS
# ==========================

fig, ax = plt.subplots(figsize=(10, 6))

# Final model performance on all tasks
final_snrs = []
for task in task_order:
    if task in eval_results['multi_task_performance']:
        final_snrs.append(eval_results['multi_task_performance'][task]['snr'])

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
bars = ax.bar(task_order, final_snrs, color=colors, alpha=0.8, edgecolor='black', linewidth=2)

# Add value labels
for bar, snr in zip(bars, final_snrs):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{snr:.2f} dB',
            ha='center', va='bottom', fontweight='bold', fontsize=11)

avg_snr = eval_results['multi_task_performance'].get('average_snr', 0)
ax.axhline(y=avg_snr, color='red', linestyle='--', linewidth=2, label=f'Average: {avg_snr:.2f} dB')

ax.set_ylabel('SNR (dB)', fontsize=12, fontweight='bold')
ax.set_title('Final DnCNN Model: Multi-Task Robustness\n(Performance on all 4 attack types)', fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.set_ylim([0, max(final_snrs) * 1.15])

plt.tight_layout()
plt.savefig('results/ewc_multi_task.png', dpi=300, bbox_inches='tight')
print("✅ Saved: results/ewc_multi_task.png")
plt.close()

# ==========================
# SAVE ANALYSIS REPORT
# ==========================

report = []

report.append("=" * 80)
report.append("EWC CONTINUAL LEARNING ANALYSIS REPORT")
report.append("=" * 80)
report.append("")

report.append("1. ACCURACY MATRIX (SNR in dB)")
report.append("-" * 80)
report.append("Rows: Model after Task | Columns: Evaluated on Task")
report.append("")
report.append("        ", end="")
for task in task_order:
    report.append(f"{task:>10s}")
report.append("")

for i, checkpoint_task in enumerate(task_order):
    line = f"{checkpoint_task:7s} "
    for j, eval_task in enumerate(task_order):
        line += f"{accuracy_matrix[i, j]:10.2f}"
    report.append(line)

report.append("")
report.append("2. TASK RETENTION ANALYSIS")
report.append("-" * 80)

for i, task in enumerate(task_order):
    if i == 0:
        continue
    
    original_snr = accuracy_matrix[i-1, i-1]
    latest_snr = accuracy_matrix[-1, i-1]
    forgetting = original_snr - latest_snr
    retention_pct = (latest_snr / original_snr * 100) if original_snr > 0 else 0
    
    report.append(f"Task {task}:")
    report.append(f"  Original SNR (after Task {task}): {original_snr:.2f} dB")
    report.append(f"  Final SNR (after all tasks):     {latest_snr:.2f} dB")
    report.append(f"  Forgetting:                      {forgetting:.2f} dB")
    report.append(f"  Retention:                       {retention_pct:.1f}%")
    report.append("")

report.append("3. NEW TASK LEARNING")
report.append("-" * 80)

for i, task in enumerate(task_order):
    snr = accuracy_matrix[i, i]
    report.append(f"Task {task}: SNR = {snr:.2f} dB (performance on own data)")

report.append("")
report.append("4. MULTI-TASK ROBUSTNESS (Final Model)")
report.append("-" * 80)

total_snr = 0
for task in task_order:
    if task in eval_results['multi_task_performance']:
        snr = eval_results['multi_task_performance'][task]['snr']
        report.append(f"  {task}: {snr:.2f} dB")
        total_snr += snr

avg_snr = total_snr / len(task_order)
report.append(f"  Average: {avg_snr:.2f} dB")

report.append("")
report.append("5. KEY INSIGHTS")
report.append("-" * 80)

# Compute metrics
fgsm_retention = (accuracy_matrix[-1, 0] / accuracy_matrix[0, 0] * 100) if accuracy_matrix[0, 0] > 0 else 0
fgsm_forgetting = accuracy_matrix[0, 0] - accuracy_matrix[-1, 0]

report.append(f"✓ FGSM task retention: {fgsm_retention:.1f}% (Forgetting: {fgsm_forgetting:.2f} dB)")

if fgsm_forgetting < 1.0:
    report.append("  → EWC successfully prevented catastrophic forgetting!")
elif fgsm_forgetting < 3.0:
    report.append("  → Some forgetting occurred, but within acceptable range")
else:
    report.append("  → Significant forgetting detected - may need higher λ or better Fisher computation")

# Task learning quality
diagonal_mean = np.mean(diagonal_values)
report.append(f"\n✓ Average task learning quality: {diagonal_mean:.2f} dB (diagonal mean)")

# Off-diagonal performance
off_diag_mean = np.mean(off_diagonal_all)
report.append(f"✓ Average generalization to other tasks: {off_diag_mean:.2f} dB (off-diagonal mean)")

report.append("")
report.append("=" * 80)

# Write report
report_text = "\n".join([str(line) for line in report])

with open('results/ewc_analysis_report.txt', 'w') as f:
    f.write(report_text)

print("\n" + report_text)
print("\n✅ Analysis report saved to results/ewc_analysis_report.txt")

# ==========================
# SUMMARY
# ==========================

print("\n" + "=" * 80)
print("📊 VISUALIZATION SUMMARY")
print("=" * 80)
print("""
Generated visualizations:
1. ewc_accuracy_matrix.png      - Heatmap of model performance across all tasks
2. ewc_diagonal_analysis.png    - Diagonal (task perf) vs off-diagonal (generalization)
3. ewc_forgetting_analysis.png  - How each task's performance degrades over time
4. ewc_multi_task.png           - Final model robustness on all 4 attacks

Generated reports:
1. ewc_analysis_report.txt      - Detailed analysis and insights

All files saved to results/ directory
""")
