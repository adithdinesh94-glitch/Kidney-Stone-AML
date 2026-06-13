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

### 2. FGSM vs Random Noise

| Epsilon | FGSM Accuracy | Random Noise Accuracy |
|---------|---------------|----------------------|
| 0.10    | 97.24%        | 99.93%                |
| 0.20    | 86.78%        | 97.67%                |
| 0.30    | 58.42%        | 93.71%                |
| 0.50    | 53.11%        | 78.85%                |

**Finding**: FGSM exploits model-specific gradients and is significantly more damaging than random image corruption.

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

**Finding**:
- DnCNN was trained only on FGSM-generated adversarial examples.
- Despite never seeing PGD attacks during training, DnCNN substantially improved robustness against PGD.
- Accuracy recovery exceeded 80 percentage points for ε = 0.03 and ε = 0.05.
- The defense appears to learn general adversarial noise characteristics rather than only FGSM-specific perturbations.
- These results suggest that the proposed defense has attack-independent behavior and can generalize to stronger iterative attacks.

### Research Impact

The original expectation was that an FGSM-trained DnCNN would fail on PGD attacks. However, the experimental results demonstrate strong cross-attack generalization. This finding strengthens the proposed defense framework and motivates further evaluation against additional attack types such as MIM (Momentum Iterative Method).

---

## Discussion & Future Work

### Key Observations

1. **Attack Strength Hierarchy**: PGD >> FGSM >> Random Noise
   - Multi-step optimization substantially improves attack effectiveness
   - Gradient-based perturbations are more damaging than random noise

2. **Defense Limitations**:
   - DnCNN performs well on FGSM but generalization to PGD is unknown
   - Possible gradient obfuscation: DnCNN may be masking gradients rather than robust defense

3. **Medical Imaging Context**:
   - Even small perturbations (ε=0.01) cause 67% accuracy drop under PGD
   - Clinical deployment requires robustness guarantees against stronger attacks

### Next Phase

- [x] Evaluate FGSM-trained DnCNN on PGD attacks
- [x] Analyze PGD defense performance
- [ ] Generate visual comparison (Original / PGD / Recovered / Noise)
- [ ] Evaluate DnCNN against MIM attacks
- [ ] Analyze defense generalization across multiple attack types
- [ ] Investigate whether EWC is necessary after multi-attack evaluation
- [ ] Develop a unified adversarial defense framework
