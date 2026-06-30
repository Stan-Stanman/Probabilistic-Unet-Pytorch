# Training Explanation (Didactic): Probabilistic U-Net End-to-End

This file collects everything we discussed in one place, in a beginner-friendly way.

Goal: explain the full training pipeline from network construction to ELBO, final loss, and backpropagation.

---

## 1. Big picture

A deterministic segmentation model gives one mask per image.
A Probabilistic U-Net gives multiple plausible masks for the same image.

Why? Because some data are ambiguous (for example, different valid boundaries).

To model this ambiguity, the network uses:

1. A latent random variable z (captures one plausible interpretation).
2. Two latent distributions:
   - Posterior q(z|x,y): image + true mask
   - Prior p(z|x): image only
3. A decoder path that uses z to generate segmentation logits.

Important:

- Posterior does NOT directly output the final mask.
- Prior does NOT directly output the final mask.
- The final mask probabilities come from the decoder head (fcomb) after combining U-Net features and z.

---

## 2. Symbols and what they mean

- x: input image patch
- y: ground-truth mask (full image-like tensor)
- y_i: ground-truth at pixel i
- z: latent code (random variable)
- q(z|x,y): posterior distribution
- p(z|x): prior distribution
- p(y|x,z): segmentation likelihood given x and z
- ELBO: training objective before sign flip
- beta: KL weight

---

## 3. Is y binary or not?

In this repository setup, binary segmentation is used.
So the whole y is a mask image, and each pixel y_i is 0 or 1.

- y_i = 1 means foreground at pixel i
- y_i = 0 means background at pixel i

If in your future project y includes more properties (size, direction), then y can become multi-channel and not purely binary. But in current BCE mask formulation, per-pixel targets are binary.

---

## 4. Network components and what they produce

### 4.1 U-Net backbone

Input: x
Output: feature map f(x)

Think: spatial representation of image content.

### 4.2 Posterior net

Input: x and y (concatenated by channel)
Output: parameters of q(z|x,y):

- mu_q
- log_sigma_q

This defines a Gaussian latent distribution.

### 4.3 Prior net

Input: x only
Output: parameters of p(z|x):

- mu_p
- log_sigma_p

This also defines a Gaussian latent distribution.

### 4.4 fcomb decoder head

Input: U-Net features f(x) and sampled z
Output: segmentation logits map s

Then sigmoid(s) gives probabilities per pixel.

---

## 5. What does "build prior/posterior distribution" mean?

It means:

1. Run a small encoder CNN.
2. Produce mu and log_sigma for latent z.
3. Create distribution objects (Normal wrapped as Independent).

It does NOT mean producing the final mask yet.

### 5.1 "Small encoder" in plain words

A compact CNN:

1. Several Conv + ReLU blocks
2. Pooling between blocks
3. Global averaging over H and W
4. 1x1 conv to output 2*latent_dim numbers
5. Split into mu and log_sigma

"Small" means: much simpler than full segmentation path; only used to parametrize latent distribution.

---

## 6. Logits: what they are

Logits are raw real-valued outputs before converting to probabilities.

For one pixel i:

- logit s_i can be any real number
- probability p_i = sigmoid(s_i)

$$
p_i = \sigma(s_i) = \frac{1}{1 + e^{-s_i}}
$$

Interpretation:

- s_i > 0 => p_i > 0.5 (leans foreground)
- s_i < 0 => p_i < 0.5 (leans background)
- s_i = 0 => p_i = 0.5 (uncertain)

Example:

- s=2 => p about 0.88
- s=0 => p=0.50
- s=-2 => p about 0.12

---

## 7. Reconstruction term in ELBO (slow explanation)

Reconstruction part is:

$$
\mathbb{E}_{q(z|x,y)}[\log p(y|x,z)]
$$

Read it as:

1. Sample z from posterior q(z|x,y)
2. Compute how probable the true mask y is given x and that z
3. Average over such z samples

### 7.1 Why is log p(y|x,z) a function of z?

Because decoder output depends on z:

- z changes logits map s
- logits map changes probabilities
- probabilities change likelihood of y

So changing z changes log p(y|x,z).

### 7.2 One-pixel math (Bernoulli)

For one pixel with predicted probability p_hat and true label y in {0,1}:

$$
p(y|x,z) = p_{hat}^{y}(1-p_{hat})^{1-y}
$$

Log form:

$$
\log p(y|x,z) = y\log p_{hat} + (1-y)\log(1-p_{hat})
$$

### 7.3 Full-mask math

Sum over pixels i:

$$
\log p(y|x,z)
= \sum_i \left[y_i\log p_i + (1-y_i)\log(1-p_i)\right]
$$

This is "how well prediction explains ground truth" in log-probability terms.

---

## 8. BCE and log-likelihood: exact relation

Binary Cross Entropy is negative log-likelihood:

$$
\text{BCE} = -\log p(y|x,z)
$$

Therefore:

- minimizing BCE == maximizing log-likelihood
- better prediction => lower BCE => higher log-likelihood

Why `BCEWithLogitsLoss` is used:

- model outputs logits, not probabilities directly
- this loss combines sigmoid + BCE in a numerically stable way

### 8.1 Tiny numeric example (2 pixels)

True labels:

- y1=1
- y2=0

Predicted probs (from logits):

- p1=0.9
- p2=0.2

Then:

$$
\log p(y|x,z) = \log(0.9) + \log(0.8) \approx -0.105 - 0.223 = -0.328
$$

So:

$$
\text{BCE} = -\log p(y|x,z) \approx 0.328
$$

If prediction is worse, BCE gets larger.

---

## 9. KL regularization: role and intuition

KL term in ELBO:

$$
D_{KL}(q(z|x,y) || p(z|x))
$$

Meaning:

- compare posterior latent distribution (mask-aware) to prior latent distribution (image-only)
- penalize them when they are far apart

Why needed:

1. Training reconstruction uses posterior-guided z.
2. Inference uses prior-guided z.
3. If posterior and prior are far apart, inference z is not what decoder learned to use.

So KL is the bridge from training to inference.

### 9.1 Teacher-student picture

- Posterior is teacher (sees x and y)
- Prior is student (sees only x)
- KL asks student to match teacher's latent behavior

### 9.2 About beta

ELBO uses beta * KL.

- high beta: stronger alignment pressure, can reduce diversity if too high
- low beta: better reconstruction freedom, risk mismatch at inference

---

## 10. Full ELBO and loss in this code

Theoretical ELBO:

$$
\mathrm{ELBO}
= \mathbb{E}_{q(z|x,y)}[\log p(y|x,z)] - \beta D_{KL}(q||p)
$$

Code uses negative form for minimization.

In this repository, implementation returns:

$$
\text{elbo\_function\_return} = -(\text{reconstruction\_loss} + \beta \cdot KL)
$$

Then training builds:

$$
\text{loss} = -\text{elbo\_function\_return} + \lambda \cdot \text{L2}
$$

So effective minimized objective is:

$$
\text{loss} = \text{reconstruction\_loss} + \beta\cdot KL + \lambda\cdot\text{L2}
$$

where lambda is very small (for regularization).

---

## 11. One training iteration, end-to-end

### Step 1: load batch

- patch x
- mask y

### Step 2: forward preparation

- build posterior q(z|x,y)
- build prior p(z|x)
- compute U-Net features f(x)

### Step 3: reconstruction and KL

- sample z from posterior (reparameterized sample)
- decode with fcomb to logits
- compute BCE reconstruction
- compute KL(q||p)

### Step 4: total loss

- loss = reconstruction + beta*KL + L2

### Step 5: backprop and update

- optimizer.zero_grad()
- loss.backward()
- optimizer.step()

---

## 12. Backpropagation in plain language

Backprop tells each trainable weight how to change to reduce future loss.

### 12.1 What gradient means

For one parameter w, gradient says:

- if w increases a little, how does loss change?

Then optimizer moves w in the direction that tends to decrease loss.

### 12.2 Where gradients flow

From reconstruction loss:

- logits -> fcomb -> U-Net features
- and through sampled z back into posterior parameters (because of reparameterization)

From KL:

- pushes both posterior parameters and prior parameters to align

From L2:

- small shrinkage pressure on selected module weights

### 12.3 Why rsample matters

Using reparameterization:

$$
z = \mu_q + \sigma_q \odot \epsilon, \quad \epsilon \sim \mathcal N(0, I)
$$

This keeps the sampling path differentiable with respect to mu_q and sigma_q.
So reconstruction signal can train posterior net too.

---

## 13. Important conceptual checkpoints

1. Prior/posterior do not directly output masks; they output latent distributions.
2. Decoder (fcomb with U-Net features) outputs logits map.
3. Sigmoid(logits) gives per-pixel probabilities.
4. BCE is negative log-likelihood for binary mask targets.
5. KL aligns training-time latent space with inference-time latent space.
6. Backprop updates all parts jointly via chain rule.

---

## 14. Common misunderstandings (and fixes)

### Misunderstanding A
"Expectation takes a variable, not a distribution."

Fix:

- Correct. The random variable is z.
- Subscript q(z|x,y) tells which distribution is used for averaging.

Equivalent notation:

$$
\mathbb{E}_{Z\sim q}[f(Z)] = \int f(z)q(z)dz
$$

### Misunderstanding B
"y is the whole mask, so why say y is 0/1?"

Fix:

- Whole y is an image tensor.
- Each pixel y_i is binary in this setup.

### Misunderstanding C
"Who predicts y, prior or posterior?"

Fix:

- Prior/posterior predict latent distribution parameters.
- Decoder predicts y probabilities from x-features + sampled z.

---

## 15. Mini numerical intuition for expectation over z

Suppose for one sample we draw two posterior z values:

- z_a gives log-likelihood = -20
- z_b gives log-likelihood = -24

Monte Carlo average estimate:

$$
\mathbb{E}_{q}[\log p(y|x,z)] \approx \frac{-20 + (-24)}{2} = -22
$$

Higher (less negative) is better.

In practice training often uses one sample per iteration for efficiency.
Across many iterations, this approximates the expectation.

---

## 16. If you extend to grain properties (future direction)

If you want to predict not only grain mask but also size/orientation, y can be multi-channel:

1. binary presence mask
2. continuous size map
3. orientation representation (for example sin and cos channels)

Then p(y|x,z) is no longer pure Bernoulli only.
You usually combine likelihood/loss terms:

- BCE for mask channel
- regression losses for continuous channels

The same variational structure (posterior/prior/ELBO/KL) can still be used.

---

## 17. Final one-paragraph summary

Training builds two latent distributions: posterior q(z|x,y) (teacher, mask-aware) and prior p(z|x) (student, image-only). A posterior sample z and U-Net features are decoded into logits, whose BCE with the true mask is the negative reconstruction log-likelihood. KL(q||p) regularizes latent alignment so inference with prior samples works. The minimized loss is reconstruction + beta*KL + L2. Backpropagation sends gradients through decoder, U-Net, posterior, and prior, updating all modules together so predictions become both accurate and inference-consistent under uncertainty.
