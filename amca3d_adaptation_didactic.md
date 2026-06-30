# AMCA3D Adaptation Guide (Didactic): From 2D Probabilistic U-Net to 3D Grain Segmentation + Orientation

This document is a first long recap of how to adapt your current 2D probabilistic segmentation setup to your real AMCA3D objective.

The goal is to be clear, practical, and easy to refine in next chats.

---

## 1. Problem restatement in plain language

Your simulator (AMCA3D) outputs a 3D cube made of many voxels.
Each voxel is in some material state, and nearby voxels form grains.

You want the model to predict:

1. Grain membership structure (which voxels belong together)
2. Grain orientation, represented as quaternions

Important physical constraint from your domain:

1. Once a grain is identified, all voxels inside that grain share the same orientation.

So orientation is a piecewise-constant 3D field: constant inside each grain, discontinuous at grain boundaries.

So this is not only "foreground/background" segmentation.
It is a structured 3D prediction problem with both:

1. Discrete structure (grain partition)
2. Continuous orientation field (quaternion per voxel or per grain)

---

## 2. Key modeling question: what is y?

In your current 2D binary setup, y is a mask image with 0/1 per pixel.

In AMCA3D, y must carry more information.

There are two levels to define it:

1. Cube-level y: what the whole training target for one 3D sample contains
2. Voxel-level y_v: what one voxel target contains

A clean way is to define y as a dictionary of aligned 3D tensors.

---

## 3. Define y at voxel level

For a voxel v, useful targets can be:

1. Grain occupancy (optional if every voxel is grain)
   - m_v in {0,1}
   - m_v=1 if voxel belongs to a valid grain region

2. Grain identity label (instance id)
   - g_v in {0,1,2,...,G}
   - indicates which grain the voxel belongs to

3. Orientation quaternion
   - q_v = (qw, qx, qy, qz)
   - unit norm: ||q_v||=1

4. Optional confidence/validity mask
   - w_v in {0,1}
   - used when orientation is undefined in some voxels

So voxel target can be thought as:

- classification-style component(s): m_v or grain-class proxy
- continuous component: quaternion q_v

Important geometric note:

- q and -q represent same physical orientation.
- Loss must be sign-invariant or account for this symmetry.

Important structural note:

- Although y stores a quaternion per voxel, those quaternions should be identical for voxels in the same grain (up to numerical noise and sign convention).

---

## 4. Define y at cube level

For one cube sample, y can be represented as:

1. `grain_id_map`: shape [D, H, W], integer IDs per voxel
2. `orientation_map`: shape [4, D, H, W], quaternion channels
3. `valid_mask`: shape [D, H, W], where orientation loss is active
4. Optional `boundary_map`: shape [D, H, W], grain boundary supervision

This cube-level y is convenient because all fields are spatially aligned.

---

## 5. First conceptual decision: what exactly to predict for grain structure?

Predicting raw grain IDs directly is hard because IDs are arbitrary (label permutation issue).

You have three main strategies:

### Strategy A: Semantic-like proxy (selected for now)

Predict:

1. Grain-vs-non-grain mask
2. Grain boundary map
3. Quaternion orientation field

Then post-process connected components to separate grains.

Pros:

1. Simpler training
2. Works with BCE/Dice style losses
3. Gives a clean first 3D baseline

Cons:

1. Instance separation relies on post-processing quality

### Strategy B: Embedding-based instance separation (recommended medium-term)

Predict an embedding vector e_v per voxel.
Voxels in same grain should have nearby embeddings; different grains should be separated.

Then cluster embeddings (mean-shift, DBSCAN, watershed with embeddings).

Pros:

1. Handles arbitrary number of grains
2. Avoids label permutation issue

Cons:

1. More complex loss and inference pipeline

### Strategy C: Fixed-K instance channels (usually less flexible)

Predict K grain channels directly.

Pros:

1. Simple head

Cons:

1. Need fixed maximum K
2. Ordering ambiguity of grains

For this document, we now treat Strategy A as the default implementation path.
Strategies B and C remain valid alternatives for later upgrades.

---

## 6. 2D to 3D: what changes mathematically and architecturally

You keep the same probabilistic logic, but all spatial operators become 3D.

### 6.1 Spatial tensors

2D tensor (image): [C, H, W]
3D tensor (cube): [C, D, H, W]

### 6.2 Layers

Replace:

1. Conv2d -> Conv3d
2. AvgPool2d -> AvgPool3d
3. ConvTranspose2d / interpolation -> 3D versions
4. 2D skip connections -> 3D skip connections

### 6.3 Prior/posterior encoders

Still output latent Gaussian parameters for z.
Only difference: encode 3D volumes.

### 6.4 Decoder head

Now produces voxel-wise logits/fields over [D,H,W].

So conceptually nothing breaks; only dimensionality and memory cost increase.

---

## 7. Probabilistic formulation in your 3D case

You can keep the same variational structure:

1. Prior: p(z|x)
2. Posterior: q(z|x,y)
3. Decoder likelihood: p(y|x,z)

The big change is p(y|x,z) is now multi-part:

1. grain-structure likelihood term(s)
2. orientation likelihood/regression term(s)

So reconstruction is no longer just one BCE; it becomes a weighted sum.

---

## 8. Proposed y design for a strong first version (Strategy A)

A practical first version:

1. `occupancy` target m in {0,1} per voxel (optional if all voxels are valid grains)
2. `boundary` target b in {0,1} per voxel
3. `quaternion` target q per voxel
4. `valid_mask` for orientation loss

Model outputs:

1. `occupancy_logits`: [1,D,H,W] (optional)
2. `boundary_logits`: [1,D,H,W]
3. `quat_raw`: [4,D,H,W]

### 8.1 Exact voxel output (what one voxel prediction contains)

For each voxel v, Strategy A predicts:

1. m_hat_v: occupancy probability (after sigmoid on occupancy logit), optional
2. b_hat_v: boundary probability (after sigmoid on boundary logit)
3. q_hat_v: normalized quaternion (4 values)

So voxel output is a compact tuple:

1. one scalar for occupancy (optional)
2. one scalar for boundary
3. four scalars for orientation

In channel form, the model head has:

1. 5 channels if occupancy is omitted: 1 boundary + 4 quaternion
2. 6 channels if occupancy is included: 1 occupancy + 1 boundary + 4 quaternion

### 8.2 How grain instances are recovered in Strategy A

Strategy A does not directly output grain IDs.
Instead, grain IDs are reconstructed by post-processing:

1. threshold occupancy (or use valid material mask)
2. threshold boundary map
3. subtract boundary from occupancy interior
4. run 3D connected components on interior voxels
5. assign resulting component index as grain ID

### 8.3 Orientation prediction under the "constant per grain" rule

With your physical rule, orientation should be constant within each connected grain.

Two practical options:

1. Predict per-voxel quaternion, then enforce consistency per grain in post-processing.
2. Predict per-voxel quaternion and add a consistency loss during training.

Recommended first implementation (simpler and robust):

1. Train with per-voxel quaternion supervision.
2. Recover grains with Strategy A post-processing.
3. For each predicted grain, compute one representative quaternion (for example normalized mean with sign alignment).
4. Assign that representative quaternion back to all voxels in that grain.

This makes final orientation piecewise constant by construction.

Then normalize quaternion prediction:

$$
\hat q = \frac{q_{raw}}{\|q_{raw}\| + \epsilon}
$$

---

## 9. Quaternion loss: very important details

You must use orientation-consistent loss, not naive L2 on raw quaternion values.

Because q and -q are equivalent, use sign-invariant geodesic-style objective.

A practical sign-invariant cosine form:

$$
L_{quat}(v) = 1 - |\langle \hat q_v, q_v \rangle|
$$

Where both quaternions are unit norm.

Properties:

1. 0 means perfect orientation match (up to sign)
2. symmetric for q and -q
3. simple and stable

Apply this only where valid_mask is 1.

### 9.1 Add grain-consistency regularization (optional but useful)

Because orientation is constant inside each grain, you can add a smoothness/consistency term inside grain interiors.

Example idea:

1. For voxel pairs inside the same grain, penalize quaternion disagreement.
2. Do not enforce this across boundaries.

A practical weighted term:

$$
L_{const} = \frac{1}{|\Omega|}\sum_{(u,v)\in\Omega} \left(1 - |\langle \hat q_u, \hat q_v \rangle|\right)
$$

Where Omega contains neighboring voxel pairs known (or estimated) to be in the same grain.

You can add this term later once baseline training is stable.

---

## 10. Grain structure losses (Strategy A)

### 10.1 Occupancy loss (optional)

Use BCEWithLogits when occupancy head is present:

$$
L_{occ} = \text{BCEWithLogits}(\text{occupancy\_logits}, m)
$$

### 10.2 Boundary loss

Use BCEWithLogits (optionally + Dice):

$$
L_{boundary} = \text{BCEWithLogits}(\text{boundary\_logits}, b)
$$

Optional: combine with Dice to handle imbalance of boundary voxels.

---

## 11. 3D reconstruction term in ELBO

In Strategy A, reconstruction part becomes:

$$
\log p(y|x,z) \propto -\left(\lambda_o L_{occ} + \lambda_b L_{boundary} + \lambda_q L_{quat}\right)
$$

So minimizing reconstruction losses corresponds to maximizing log-likelihood proxy.

---

## 12. Full training objective (adapted)

A practical minimization objective for Strategy A:

$$
L_{total} =
\lambda_o L_{occ}
+ \lambda_b L_{boundary}
+ \lambda_q L_{quat}
+ \lambda_c L_{const}
+ \beta D_{KL}(q(z|x,y)\|p(z|x))
+ \lambda_{reg} L2
$$

Interpretation:

1. first four terms: reconstruction/fit to target fields (occupancy, boundary, orientation, grain-consistency)
2. KL: align posterior and prior latent spaces
3. L2: weight regularization

Note:

- Set lambda_c=0 for first baseline runs.
- Turn it on after grain masks become reasonably accurate.

This mirrors your current 2D probabilistic logic, but with richer y.

---

## 13. Backpropagation in the adapted model

Backprop still works the same way.

Gradients come from:

1. occupancy loss path (if used)
2. boundary loss path
3. quaternion loss path
4. KL path

They flow through decoder, 3D U-Net backbone, and latent networks.

If you use posterior z sampling with reparameterization:

$$
z = \mu_q + \sigma_q \odot \epsilon
$$

then reconstruction gradients also update posterior parameters.

KL updates both posterior and prior parameters.

---

## 14. What is y at cube vs voxel level (final explicit answer)

### Cube-level y

A structured set of aligned 3D tensors:

1. grain_id_map [D,H,W]
2. occupancy_map [D,H,W] (optional)
3. boundary_map [D,H,W]
4. orientation_quaternion [4,D,H,W]
5. valid_mask [D,H,W]

### Voxel-level y_v

A tuple per voxel:

1. occupancy label (optional)
2. boundary label
3. quaternion orientation (unit quaternion)
4. optional validity flag

So yes, y is no longer a single binary mask in your target use case.

And with your new constraint, orientation in y is best understood as:

1. stored per voxel for convenience,
2. but physically defined per grain,
3. therefore expected to be constant within each grain.

---

## 15. Minimal migration path from your current code

### Phase 1: deterministic 3D baseline first

1. Convert UNet blocks to 3D ops
2. Predict occupancy (optional) + boundary + quaternion (no probabilistic latent yet)
3. Validate data pipeline, losses, and metrics

### Phase 2: add probabilistic latent branch

1. Introduce 3D prior/posterior encoders
2. Keep same ELBO structure
3. Start with small latent_dim (for memory)

### Phase 3: add robust grain instance modeling

1. Improve Strategy A post-processing (morphology + connected components tuning)
2. Evaluate grain-wise metrics
3. Optionally upgrade to Strategy B if instance quality plateaus

This staged approach reduces debugging complexity.

---

## 16. Data and annotation requirements checklist

You will need, per cube:

1. input physical fields from simulator (channels to define)
2. grain ID map ground truth
3. quaternion orientation ground truth
4. mask of valid voxels (if needed)

And preprocessing:

1. quaternion normalization check
2. consistent sign convention handling
3. patch extraction strategy for 3D memory limits
4. class imbalance handling for boundary voxels

---

## 17. Metrics to track from the beginning

For grain structure:

1. voxel IoU / Dice for occupancy and boundary
2. instance metrics from post-processed grain IDs: ARI, VI, panoptic-style scores

For orientation:

1. mean angular error from quaternion dot product
2. percentile errors (P50/P90)
3. intra-grain orientation variance (should be close to zero)

For probabilistic quality:

1. KL magnitude over training
2. sample diversity across z
3. reconstruction quality vs prior-sample quality

---

## 18. Practical cautions in 3D

1. Memory becomes the main constraint.
   Use patch-based training, mixed precision, and careful batch size.

2. 3D augmentations must preserve quaternion semantics.
   If rotating cubes, rotate target orientations consistently.

3. Quaternion sign symmetry must be respected in loss/metrics.

4. Beta and loss weights need tuning jointly.
   Start simple and add complexity gradually.

---

## 19. Suggested first concrete target format (ready for coding, Strategy A)

For each training sample, store:

1. `x`: float tensor [C_in, D, H, W]
2. `grain_id`: int tensor [D, H, W]
3. `occupancy`: float tensor [1, D, H, W] (optional if always valid)
3. `boundary`: float tensor [1, D, H, W]
4. `quat`: float tensor [4, D, H, W] (unit normalized)
5. `valid`: float tensor [1, D, H, W]

Model outputs initially:

1. `occupancy_logits`: [1, D, H, W] (optional)
2. `boundary_logits`: [1, D, H, W]
3. `quat_raw`: [4, D, H, W] -> normalized to `quat_pred`

Then add probabilistic z in the next stage.
Strategies B/C can be introduced later if Strategy A instance quality is insufficient.

---

## 20. Final recap

You are moving from a 2D binary probabilistic segmentation to a 3D multi-output probabilistic field prediction.

The conceptual core remains:

1. prior p(z|x)
2. posterior q(z|x,y)
3. decoder p(y|x,z)
4. ELBO-like objective with KL regularization

What changes is the definition of y:

1. from one binary mask
2. to a structured 3D target that includes grain structure and quaternion orientation.

With your latest domain rule, orientation is piecewise constant:

1. each predicted grain should have one shared quaternion,
2. variations should appear mainly across grain boundaries, not inside grains.

This document is intentionally a first blueprint. In next chats we can turn each section into exact code changes, starting from the 3D data loader and output heads.
