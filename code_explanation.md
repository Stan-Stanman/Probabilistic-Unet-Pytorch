# Detailed Training Explanation: Probabilistic U-Net (Prior and Posterior)

This document explains, step by step, what happens during training in this repository, with emphasis on how the **posterior** and **prior** networks shape uncertainty-aware segmentation.

## 1. Why this model exists

In ambiguous segmentation tasks, a single image can have multiple valid masks. A deterministic U-Net usually learns an average answer, while Probabilistic U-Net learns a **distribution of plausible answers**.

The key idea is to condition segmentation not only on image features but also on a latent variable $z$:

$$
y \sim p_\theta(y \mid x, z), \quad z \sim p_\theta(z \mid x)
$$

At training time, another distribution is learned:

$$
q_\phi(z \mid x, y)
$$

where $q_\phi$ is the posterior network that can see the ground truth mask.

## 2. Components in this codebase

The implementation in `probabilistic_unet.py` combines four blocks:

1. **Backbone U-Net (`self.unet`)**
	Produces a high-resolution feature map from the input image $x$.

2. **Prior network (`self.prior`)**
	Learns $p_\theta(z \mid x)$ from image only.

3. **Posterior network (`self.posterior`)**
	Learns $q_\phi(z \mid x, y)$ from image and ground-truth segmentation.

4. **Feature-combiner (`self.fcomb`)**
	Merges U-Net feature map and latent sample $z$, then outputs segmentation logits.

Both prior and posterior are modeled as axis-aligned Gaussian distributions, implemented through `Normal` wrapped in `Independent`.

## 3. What happens in one training iteration

Using `train_model.py`, each batch does:

1. Load image patch and one sampled annotation mask.
2. Forward pass with training mode:
	- Build posterior distribution with $(x, y)$.
	- Build prior distribution with $(x)$.
	- Build U-Net feature map from $x$.
3. Compute ELBO via `net.elbo(mask)`.
4. Add L2 regularization for prior, posterior, and fcomb.
5. Backpropagate and update parameters.

Code-level objective:

$$
	ext{loss} = -\text{ELBO} + \lambda \cdot \text{L2}, \quad \lambda = 10^{-5}
$$

## 4. Forward pass details (training mode)

Inside `ProbabilisticUnet.forward(patch, segm, training=True)`:

1. **Posterior pass**
	The posterior receives image and mask concatenated in channel dimension and outputs distribution parameters $(\mu_q, \sigma_q)$.

2. **Prior pass**
	The prior receives image only and outputs $(\mu_p, \sigma_p)$.

3. **U-Net feature extraction**
	`self.unet.forward(patch, False)` produces a deterministic feature tensor $f(x)$.

Important: in this implementation, the segmentation output is not finalized in `forward`; instead, it is produced later by `reconstruct()`/`sample()` from the latent distributions.

## 5. ELBO decomposition in this implementation

Training optimizes a variational lower bound:

$$
\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q_\phi(z\mid x,y)}[\log p_\theta(y\mid x,z)] - \beta\,D_{KL}\left(q_\phi(z\mid x,y)\,\|\,p_\theta(z\mid x)\right)
$$

### 5.1 Reconstruction term

- A latent sample is drawn from the posterior (or posterior mean, depending on option).
- `fcomb` combines that sample with U-Net feature map to get segmentation logits.
- `BCEWithLogitsLoss` compares logits and ground truth mask.

This term teaches the model: "with a good latent explanation from the posterior, reconstruct the observed annotation."

### 5.2 KL divergence term

- KL is computed between posterior and prior distributions.
- In your code this uses `torch.distributions.kl_divergence` with `Independent(Normal(...))`.
- The `beta` hyperparameter (set to `10.0` in `train_model.py`) scales this regularization.

This term teaches the model: "make posterior latent codes explainable by the image-only prior."

## 6. Intuition: role of prior vs posterior during learning

Think of posterior as a teacher and prior as a student:

1. Posterior sees $(x, y)$, so it can pick latent codes that tightly explain the exact target mask.
2. Decoder learns to reconstruct masks from those latent codes and image features.
3. Prior, seeing only $x$, is pushed toward posterior by KL minimization.
4. Over many examples, prior learns where plausible latent modes live for each image.

Without posterior, learning meaningful latent structure is hard. Without prior, inference is impossible (no access to $y$ at test time).

## 7. Why this supports multiple plausible segmentations

At inference, only prior is available:

$$
z^{(k)} \sim p_\theta(z\mid x), \quad \hat{y}^{(k)} = \text{Decoder}(f(x), z^{(k)})
$$

Different samples $z^{(k)}$ produce different plausible masks. This is the core probabilistic behavior.

In deterministic U-Net, a single forward pass gives one mask. Here, one image can generate a family of masks.

## 8. What exactly the learned weights encode

The model parameters collectively learn:

1. **Image representation** via U-Net encoder-decoder features.
2. **Latent geometry** in prior and posterior (means and variances as functions of input).
3. **Conditioned decoding rule** in fcomb for mapping $(f(x), z)$ to logits.
4. **Uncertainty allocation** across latent dimensions and segmentation regions.

So uncertainty is not stored in one place; it emerges from joint training of all components under ELBO.

## 9. Data ambiguity in LIDC and random mask sampling

In `load_LIDC_data.py`, each image has multiple valid masks and one is sampled randomly per access.

This is useful because the same image appears with different target annotations over training, encouraging posterior and prior to model annotation variability rather than forcing one fixed contour.

## 10. Practical effects of key hyperparameters

1. **`latent_dim`**
	Controls capacity of uncertainty representation. Too small can underfit ambiguity; too large can be harder to regularize.

2. **`beta` (KL weight)**
	Higher values force prior/posterior alignment and can reduce diversity if too strong. Lower values improve reconstruction but may weaken calibration of prior.

3. **`no_convs_fcomb` and U-Net width**
	Influence how effectively latent signals modulate spatial predictions.

## 11. Training vs inference summary

Training uses both distributions:

1. Posterior for reconstruction guidance.
2. Prior as inference-time target.
3. KL to align them.

Inference uses only prior:

1. Sample $z$ from image-conditioned prior.
2. Decode with U-Net feature map and fcomb.
3. Repeat sampling for multiple plausible segmentations.

This is exactly how the model turns annotation ambiguity into a learned probabilistic segmentation mechanism.

