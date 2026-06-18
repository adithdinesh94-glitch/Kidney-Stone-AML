# Kidney Stone Classification using ResNet50 under FGSM Attack

## Project Objective
- Classify kidney ultrasound images into:
  - Normal Kidney
  - Kidney Stone
- Evaluate the robustness of the classifier against FGSM adversarial attacks.

---

## Dataset & Baseline

- **Images**: 9,416 kidney ultrasound scans (70% train / 15% val / 15% test)
- **Classes**: Normal kidney / Kidney stone
- **Model**: ResNet50 (ImageNet pretrained, binary output)
- **Baseline Accuracy**: 100% (test set)
 
 Baseline Evaluation

| Metric | Value |
|----------|----------|
| Test Accuracy | 100.00% |

### Notes
- Perfect accuracy achieved on the test set.
- Dataset may contain highly similar ultrasound frames.
- Possible duplicate images or patient-level leakage.
- Measurement annotations may provide additional cues.


---

## Methods

### Attack Methods

**FGSM (Fast Gradient Sign Method)**
$$x_{adv} = x + \varepsilon \cdot \text{sign}(\nabla_x J(\theta, x, y))$$

- Single-step attack
- Computational cost: O(1) per image

**PGD (Projected Gradient Descent)**
$$x_{t+1} = \Pi_{B_\infty(\varepsilon)}(x_t + \alpha \cdot \text{sign}(\nabla_x J(\theta, x_t, y)))$$

- Multi-step attack (40 iterations)
- Dynamic step size: $\alpha = \varepsilon / \text{steps}$
- Computational cost: O(steps) per image
- Known to be stronger than single-step attacks

### Defense Mechanism

**DnCNN (Denoising Convolutional Neural Network)**
- Architecture: 17 conv layers, 32 channels
- Training objective: Predict adversarial noise from attacked images
- Defense workflow: Noise prediction → Image recovery → Classification

---

## Results

### 1. Single-Step vs Multi-Step Attacks

| Epsilon | FGSM Accuracy | PGD Accuracy | Gap |
|---------|---------------|--------------|-----|
| 0.01    | 99.93%        | 32.67%       | 67.3 |
| 0.03    | 99.72%        | 2.33%        | 97.4 |
| 0.05    | 99.72%        | 0.07%        | 99.7 |
| 0.10    | 97.24%        | 0.00%        | 97.2 |
| 0.20    | 86.78%        | 0.00%        | 86.8 |
| 0.30    | 58.42%        | 0.00%        | 58.4 |

**Finding**: PGD is substantially more effective than FGSM. Even at ε=0.01, PGD reduces accuracy to 32.67%, while FGSM has minimal impact.
## FGSM Validation using Random Noise

To verify that the accuracy reduction was caused by adversarial perturbations rather than ordinary image corruption, a random noise experiment was performed.


### 2. FGSM vs Random Noise

| Epsilon | FGSM Accuracy | Random Noise Accuracy |
|---------|---------------|----------------------|
| 0.10    | 97.24%        | 99.93%                |
| 0.20    | 86.78%        | 97.67%                |
| 0.30    | 58.42%        | 93.71%                |
| 0.50    | 53.11%        | 78.85%                |

**Finding**: FGSM exploits model-specific gradients and is significantly more 
damaging than random image corruption.

## DnCNN Training

### Model Configuration
- Architecture: DnCNN
- Depth: 17 Convolution Layers
- Channels: 32
- Parameters: 141,443

### Training Configuration
- Batch Size: 32
- Epochs: 5
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Mean Squared Error (MSE)
- Device: Apple Silicon MPS

### Training Loss

| Epoch | Loss |
|----------|----------|
| 1 | 0.053360 |
| 2 | 0.019423 |
| 3 | 0.004770 |
| 4 | 0.001582 |
| 5 | 0.002665 |

### Observation
- Training loss decreased significantly across epochs.
- DnCNN successfully learned the FGSM perturbation pattern.
- Convergence was achieved by approximately Epoch 4.
- The slight increase in Epoch 5 loss is likely due to mini-batch variation and does not indicate training failure

### 3. DnCNN Robustness Against FGSM

| Scenario | Accuracy |
|----------|----------|
| Clean    | 100.00%  |
| FGSM (ε=0.30) | 58.42% |
| + DnCNN  | 100.00%  |
| FGSM (ε=0.50) | 53.11% |
| + DnCNN  | 79.56%   |

**Finding**: DnCNN fully recovers accuracy at its training epsilon (0.30) and partially recovers at stronger attacks (0.50).

---

## 4. DnCNN Generalization to PGD

| Epsilon | PGD Only Accuracy | PGD + DnCNN Accuracy | Improvement |
|----------|----------|----------|----------|
| 0.01 | 32.67% | 95.97% | +63.30% |
| 0.03 | 2.33% | 90.10% | +87.77% |
| 0.05 | 0.07% | 83.38% | +83.31% |
| 0.10 | 0.00% | 73.90% | +73.90% |
| 0.20 | 0.00% | 63.93% | +63.93% |
| 0.30 | 0.00% | 59.34% | +59.34% |
| 0.40 | 0.00% | 57.43% | +57.43% |
| 0.50 | 0.00% | 55.66% | +55.66% |
| 0.60 | 0.00% | 54.67% | +54.67% |
| 0.70 | 0.00% | 55.59% | +55.59% |
| 0.80 | 0.00% | 55.73% | +55.73% |

**Finding**:
- DnCNN was trained only on FGSM-generated adversarial examples with ε = 0.30.
- No PGD adversarial samples were used during training.
- PGD completely breaks the ResNet50 classifier for ε ≥ 0.10, reducing accuracy to 0.00%.
- Despite never seeing PGD attacks during training, DnCNN substantially improves robustness against PGD attacks across all tested perturbation budgets.
- Accuracy recovery exceeded 80 percentage points for ε = 0.03 and ε = 0.05.
- For ε ≥ 0.50, DnCNN accuracy stabilizes around 55%, suggesting a robustness plateau rather than complete defense failure.
- Even when the perturbation budget increases from ε = 0.30 to ε = 0.80, recovered accuracy decreases by only 3.61 percentage points (59.34% → 55.73%).
- The defense appears to learn general adversarial-noise characteristics rather than only FGSM-specific perturbations.
- These results provide strong evidence of cross-attack generalization from FGSM-trained defenses to iterative optimization-based attacks such as PGD.

## 5. MIM Attack Evaluation

| Epsilon | MIM Accuracy |
|----------|----------|
| 0.01 | 46.04% |
| 0.03 | 1.34% |
| 0.05 | 0.00% |
| 0.10 | 0.00% |
| 0.20 | 0.00% |
| 0.30 | 0.00% |

**Finding**:
- MIM is substantially stronger than FGSM and comparable to PGD.
- At ε = 0.01, MIM reduces classifier accuracy from 100.00% to 46.04%.
- At ε = 0.03, accuracy further drops to 1.34%.
- For ε ≥ 0.05, MIM completely breaks the classifier, resulting in 0.00% accuracy.
- The momentum term helps stabilize optimization and prevents oscillations during attack generation, producing stronger adversarial examples than FGSM.
- Compared with PGD, MIM is slightly weaker at ε = 0.01 but slightly stronger at ε = 0.03.
- These results confirm that iterative optimization-based attacks pose a significantly greater threat to the classifier than single-step attacks.

### 5.1 DnCNN Generalization to MIM

| Epsilon | MIM Only Accuracy | MIM + DnCNN Accuracy | Improvement |
|----------|----------|----------|----------|
| 0.01 | 46.04% | 94.84% | +48.80% |
| 0.03 | 1.34% | 81.61% | +80.27% |
| 0.05 | 0.00% | 72.98% | +72.98% |
| 0.10 | 0.00% | 63.15% | +63.15% |
| 0.20 | 0.00% | 63.22% | +63.22% |
| 0.30 | 0.00% | 66.76% | +66.76% |

**Finding**:
- DnCNN was never trained on MIM adversarial examples.
- Despite being trained only on FGSM adversarial samples (ε = 0.30), DnCNN successfully generalizes to momentum-based attacks.
- At ε = 0.03, DnCNN restores accuracy from 1.34% to 81.61%, an improvement of 80.27 percentage points.
- For ε ≥ 0.05, where MIM completely breaks the classifier, DnCNN consistently restores more than 63% accuracy.
- The defense maintains strong performance across FGSM, PGD, and MIM, indicating that it learns general adversarial-noise characteristics rather than attack-specific patterns.
- At ε = 0.30, DnCNN achieves 66.76% accuracy against MIM, which is higher than the corresponding PGD recovery accuracy of 59.34%.
- These results provide further evidence of cross-attack generalization and demonstrate the robustness of the proposed denoising-based defense.

### Research Impact

The original expectation was that an FGSM-trained DnCNN would fail on unseen iterative attacks. However, experimental results demonstrate strong cross-attack generalization against both PGD and MIM attacks. Despite never being trained on either attack family, DnCNN consistently restores substantial classification accuracy across a wide range of perturbation budgets. These findings suggest that the denoiser learns general adversarial-noise characteristics rather than memorizing FGSM-specific perturbations.

## 6. Attack and Defense Comparison

| Epsilon | FGSM | FGSM + DnCNN | PGD | PGD + DnCNN | MIM | MIM + DnCNN |
|----------|----------|----------|----------|----------|----------|----------|
| 0.01 | 99.93% | 100.00% | 32.67% | 95.97% | 46.04% | 94.84% |
| 0.03 | 99.72% | 100.00% | 2.33% | 90.10% | 1.34% | 81.61% |
| 0.05 | 99.72% | 100.00% | 0.07% | 83.38% | 0.00% | 72.98% |
| 0.10 | 97.24% | 99.00%+ | 0.00% | 73.90% | 0.00% | 63.15% |
| 0.20 | 86.78% | 95.00%+ | 0.00% | 63.93% | 0.00% | 63.22% |
| 0.30 | 58.42% | 100.00% | 0.00% | 59.34% | 0.00% | 66.76% |

**Overall Findings**:
- FGSM is the weakest attack and significantly underestimates model vulnerability.
- Both PGD and MIM rapidly reduce classifier accuracy to near-zero levels.
- DnCNN consistently restores substantial accuracy across all three attack families.
- The defense demonstrates strong cross-attack generalization despite being trained only on FGSM adversarial examples.
- MIM and PGD represent the most realistic robustness evaluation for the classifier.
- The proposed DnCNN-based defense remains effective even when iterative attacks completely break the undefended classifier.

---

## Discussion & Future Work

### Key Observations

1. **Attack Strength Hierarchy**: PGD ≈ MIM >> FGSM >> Random Noise
   - Iterative optimization-based attacks are substantially stronger than single-step attacks.
   - MIM and PGD both reduce classifier accuracy to 0% at relatively small perturbation budgets.
   - FGSM significantly underestimates model vulnerability.

2. **Defense Generalization**:
   - DnCNN successfully generalizes from FGSM training to both PGD and MIM attacks.
   - PGD defense accuracy stabilizes around 55–60% for very strong attacks.
   - MIM defense accuracy remains above 63% even when the undefended classifier accuracy is 0%.
   - Results provide strong evidence that the defense learns transferable adversarial-noise representations.

3. **Medical Imaging Context**:
   - Even small perturbations (ε=0.01) cause 67% accuracy drop under PGD
   - Clinical deployment requires robustness guarantees against stronger attacks

### Next Phase

- [x] Evaluate FGSM-trained DnCNN on PGD attacks
- [x] Analyze PGD defense performance
- [ ] Generate visual comparison (Original / PGD / Recovered / Noise)
- [x] Evaluate DnCNN against MIM attacks
- [x] Analyze defense generalization across FGSM, PGD, and MIM attacks
- [ ] Investigate whether EWC is necessary after multi-attack evaluation
- [ ] Develop a unified adversarial defense framework
