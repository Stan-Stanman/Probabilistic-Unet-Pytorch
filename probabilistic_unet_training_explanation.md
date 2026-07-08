# Probabilistic U-Net training: what the prior and posterior do

During training, this model learns a **distribution over possible segmentations**, not just one fixed mask.

## What each part does

- **U-Net**: extracts image features from the input patch.
- **Posterior network**: takes **image + ground-truth mask** and learns  
  `q(z | x, y)`, the latent distribution that explains the training label.
- **Prior network**: takes **image only** and learns  
  `p(z | x)`, the latent distribution available at test time.
- **Fcomb / decoder**: combines the U-Net features with a sampled latent vector `z` to produce the final segmentation logits.

## What happens in training

1. The image patch goes through the U-Net to get feature maps.
2. The **posterior** also sees the mask, so it can infer a latent code that matches the target segmentation.
3. The **prior** sees only the image, so it learns to predict a similar latent distribution without access to the mask.
4. A latent sample is drawn from the posterior.
5. That latent sample is combined with the U-Net features and decoded into a segmentation prediction.
6. The model is trained with:
   - **reconstruction loss**: how close the prediction is to the ground-truth mask
   - **KL divergence**: how close the posterior distribution is to the prior distribution

The objective is the **ELBO**:

```text
ELBO = reconstruction term - beta * KL(q(z|x,y) || p(z|x))
```

So the model learns:

- to reconstruct the mask well, and
- to make the prior approximate the posterior.

## What the weights represent

The weights are the learned parameters of the convolutional layers in:

- the U-Net
- the prior encoder
- the posterior encoder
- the Fcomb decoder

They are not direct "meaning labels"; they are the numeric values that define how each layer transforms its input into features, latent means, latent variances, and segmentation logits.

## Why both prior and posterior are needed

- **Posterior** is used during training because the mask is available.
- **Prior** is what you use at inference time, when the mask is unknown.

This is what lets the network generate **multiple plausible segmentations** for the same image.

