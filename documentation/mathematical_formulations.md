# Mathematical formulations used in this project

## Detection output
D = {(b_i, c_i, p_i)}, i = 1..N where b_i is a box, c_i a class and p_i a confidence. Boxes below the confidence
threshold (0.25 in the application) are discarded and overlapping boxes are merged by non-maximum suppression (IoU 0.5).

## Intersection over Union
IoU = Area(B_pred intersect B_gt) / Area(B_pred union B_gt)

## Precision, recall, F1
Precision = TP / (TP + FP) Recall = TP / (TP + FN) F1 = 2 * Precision * Recall / (Precision + Recall)
A prediction is a true positive when its class is right and IoU with an unmatched ground-truth box exceeds the threshold.

## Average precision
For one class, AP is the area under the precision-recall curve obtained by sweeping the confidence threshold
(101-point interpolation in Ultralytics). mAP50 averages AP over classes at IoU 0.50. mAP50-95 also averages over the IoU
thresholds 0.50, 0.55, ..., 0.95. Higher IoU thresholds demand tighter boxes, so mAP50-95 is always lower than mAP50.

## YOLOv8 training loss
L = lambda_box * L_CIoU + lambda_dfl * L_DFL + lambda_cls * L_BCE (weights 7.5, 1.5, 0.5 in the default settings)
CIoU adds a centre-distance and aspect-ratio penalty to 1 - IoU. DFL treats each box edge as a distribution over discrete
offsets. L_BCE is binary cross-entropy: L = -(1/N) sum[y log p + (1 - y) log(1 - p)].

## Optimisation
theta_(t+1) = theta_t - eta * grad L(theta_t) is plain gradient descent; this project used AdamW (adaptive step sizes
plus decoupled weight decay) with a cosine learning-rate schedule.

## Colour extraction (classical)
1. Crop the central 60% of the box. 2. Convert pixels from RGB to CIELAB. 3. Run k-means (k = 3) in LAB space. 4. Take the
cluster with the most pixels and use its median colour. 5. Name it by the nearest palette colour under CIEDE2000, a
perceptual colour-difference formula (Delta E). Small items on skin first drop pixels inside a YCrCb skin range
(133 <= Cr <= 173, 77 <= Cb <= 127).

## Latency statistics
For latencies t_1..t_n: mean = (1/n) sum t_i, median = middle value, P95 = value below which 95% of runs fall,
throughput (FPS) = 1000 / median_ms.

## Segmentation (GrabCut baseline) and mask metrics
GrabCut labels each pixel p as foreground or background by minimising the energy
E(alpha) = sum_p U(alpha_p, colour_p) + gamma * sum_{p,q neighbours} [alpha_p != alpha_q] * exp(-beta * ||colour_p - colour_q||^2)
where U is the negative log-likelihood of the pixel's colour under a Gaussian mixture model for foreground or background, and
the second term penalises label changes between similar neighbouring pixels. The minimum is found by graph cut; the colour
models are re-estimated and the cut repeated (3 iterations here). The box is the initialisation: pixels outside it are
background.

For a predicted mask M_pred and a ground-truth mask M_gt (sets of pixels):
IoU = |M_pred intersect M_gt| / |M_pred union M_gt| Dice = 2 |M_pred intersect M_gt| / (|M_pred| + |M_gt|)
Precision = |M_pred intersect M_gt| / |M_pred| Recall = |M_pred intersect M_gt| / |M_gt|
Pixel accuracy = share of pixels with the same label in both masks, measured inside the box (over the whole image the
background would dominate it).

## Embeddings and retrieval metrics
An image encoder f_theta maps a garment crop I to a vector z = f_theta(I) in R^d, L2-normalised so that ||z|| = 1. Visual similarity
is the cosine similarity: sim(A, B) = (A . B) / (||A|| ||B||) = A . B for unit vectors. CLIP-style encoders are trained with a
contrastive loss that pulls the embeddings of matching image-text pairs together and pushes mismatched pairs apart.

For a query, the other items are ranked by similarity and rel_j in {0, 1} says whether the j-th result is relevant; R is the number
of relevant items in the gallery (excluding the query itself):
P@K = (1/K) sum_{j<=K} rel_j R@K = (1/R) sum_{j<=K} rel_j MRR = mean over queries of 1 / (rank of the first relevant result)
AP@K = (1/min(K, R)) sum_{j<=K} P@j * rel_j (MAP@K is its mean over queries)
DCG@K = sum_{j<=K} rel_j / log2(j + 1) NDCG@K = DCG@K / IDCG@K, where IDCG@K is the DCG of a perfect ranking
Queries with R = 0 cannot be scored and are excluded. The chance level of P@K is the average of R / (N - 1) over queries.
