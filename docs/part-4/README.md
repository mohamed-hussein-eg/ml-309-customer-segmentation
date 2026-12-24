# Part 4 — Pre-processing, Scaling and Gaussian Mixture

**Owner:** Mohamed Essam Sadek Abdelhamid
**Topic:** Pre-processing, scaling and Gaussian Mixture
**Branch:** `part-4-mohamed-essam`

## What goes in this part

- Why clustering needs scaling before it can work, and what happens without it.
- The five customer features used, and where they come from.
- `log1p` on the skewed features, then `StandardScaler`, checked against `RobustScaler`.
- Gaussian Mixture on the same matrix, and where it lands against the other models.
- The numbers each step produced, taken from the notebook's own outputs.

## Features and scaling

The cleaned transactions leave 392,692 rows for 4,338 customers (from 541,909 rows and 149,217 removed: duplicates, missing `CustomerID`, non-positive quantity or price). Each customer is described by five features:

| Feature | Meaning |
| --- | --- |
| `Recency` | Days since the customer's last purchase, against a reference date of the last invoice date + 1 day |
| `Frequency` | Number of distinct invoices |
| `Monetary` | Total amount spent |
| `Avg_Order_Value` | Mean invoice value, built from invoice totals rather than transaction lines |
| `Total_Items` | Total quantity purchased |

Frequency, Monetary, Avg_Order_Value and Total_Items are strongly right-skewed. Monetary runs from 3.75 to 280,206.02 with a median of 668.57 and a mean of 2,048.69, and Avg_Order_Value reaches 84,236.25. Those four columns get `log1p` (clipped at zero first), then all five columns go through `StandardScaler` so each has zero mean and unit variance. Nothing is clipped or dropped beyond that: Recency stays in days and is only standardised, and the original `rfm` table is kept for business interpretation.

Scaling is not cosmetic here. K-Means and GMM both work on distances and variances, so without it Monetary, whose variance is several orders of magnitude above Frequency's, would decide the clustering on its own.

### StandardScaler against RobustScaler

Both scalers were fitted on the same transformed matrix and K-Means was refitted at k = 2:

| Scaler | Model | Clusters | Silhouette | Davies-Bouldin |
| --- | --- | --- | --- | --- |
| StandardScaler | K-Means | 2 | 0.360 | 1.036 |
| RobustScaler | K-Means | 2 | 0.347 | 1.083 |

`RobustScaler` (median and interquartile range) scores slightly worse on both metrics. Once `log1p` has already pulled in the tail, centring on the median and dividing by the IQR compresses the bulk of the customers and gives up separation that mean and standard deviation keep. `StandardScaler` is therefore the scaler used for the rest of the project.

## Gaussian Mixture

`GaussianMixture` is fitted on the same scaled matrix with two components, `n_init=3` and `random_state=42`. Unlike K-Means it does not cut the customers with a hard boundary: it fits one Gaussian per component and gives every customer a probability of belonging to each, which is what makes the assignment soft. The cluster labels used for scoring take the component with the highest probability.

| Model | Clusters | Noise % | Silhouette | Davies-Bouldin |
| --- | --- | --- | --- | --- |
| K-Means (k=2) | 2 | 0.000 | 0.360 | 1.036 |
| Birch (k=2) | 2 | 0.000 | 0.353 | 0.982 |
| Agglomerative (k=2) | 2 | 0.000 | 0.341 | 1.095 |
| GMM (k=2) | 2 | 0.000 | 0.300 | 1.219 |
| DBSCAN (eps=0.7, min=15) | 2 | 4.472 | 0.282 | 1.294 |

k = 2 is not picked inside this part: it is the value the GridSearchCV tuning of K-Means selected for the project (best cross-validated silhouette 0.3601). Every model above uses that same k on the same matrix, so the comparison is like for like.

## Reading the result

GMM comes out at 0.300 silhouette and 1.219 Davies-Bouldin, below K-Means (0.360 / 1.036) and below Birch and Agglomerative as well. That is expected rather than a fault in the fit. K-Means minimises within-cluster variance directly and so is favoured by silhouette on this kind of feature space, while a mixture model fits elliptical, overlapping components and tolerates soft boundaries that a hard index scores as error. What GMM adds is the probability per customer: a customer sitting between the two segments gets a split like 0.6 / 0.4 instead of being forced to one side, which is what the segmentation discussion needs when a customer is close to the boundary. The hard-index comparison alone understates that, and the model comparison should not be read as GMM being a worse description of the customers.

Birch has the lowest Davies-Bouldin (0.982) while K-Means has the highest silhouette, so the two metrics do not agree on a single winner. Part 6 compares every model on both and picks the final one.

All figures on this page are the values printed by the notebook's own cell outputs; no plot output is saved in the notebook and the team repository's part-4 `figures/` folder is empty, so there are no images to reference here.
