"""Check the published linear-model examples and their mathematical claims.

Requires NumPy, SciPy and scikit-learn. No downloads or external experiments.
"""
from pathlib import Path
import hashlib
import re
import numpy as np
from scipy.special import expit, softmax
from sklearn.datasets import make_blobs
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV, LogisticRegression, Lasso
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT / "00 Учебник/01 Классическое машинное обучение/02 Линейная регрессия и классификация.md"
chapter_text = CHAPTER.read_text()
blocks = re.findall(r"```python\n(.*?)```", chapter_text, re.S)
assert len(blocks) == 6
scope = {}
for i, code in enumerate(blocks):
    exec(compile(code, f"{CHAPTER}:python-{i+1}", "exec"), scope)

# The same scores yield different outputs for exclusive classes and labels.
np.testing.assert_allclose(scope["one_class"], [12/19, 6/19, 1/19])
np.testing.assert_allclose(scope["topic_probs"], [4/5, 2/3, 1/4])
np.testing.assert_allclose(expit(scope["topic_scores"][0] - scope["topic_scores"][1]), 2/3)
np.testing.assert_allclose(softmax(scope["topic_scores"][:2])[0], 2/3)

# Reproduce only the two in-sample accuracy labels in the source figure.
plot_X, plot_y = make_blobs(n_samples=1000, centers=[[-5, 0], [0, 1.5], [5, -1]],
                            random_state=40)
plot_X = plot_X @ [[.4, .2], [-.4, 1.2]]
joint_plot = LogisticRegression().fit(plot_X, plot_y)
ovr_plot = OneVsRestClassifier(LogisticRegression()).fit(plot_X, plot_y)
np.testing.assert_allclose([joint_plot.score(plot_X, plot_y), ovr_plot.score(plot_X, plot_y)],
                           [.995, .976])

# A standardized model and its raw-coordinate form are the same fitted score.
np.testing.assert_allclose(scope["raw_weights"], [.4, -.5])
np.testing.assert_allclose([scope["raw_intercept"], scope["raw_score"]], [-6.5, 3])
np.testing.assert_allclose(scope["standardized_point"], [1, -1.5])
np.testing.assert_allclose(expit(scope["raw_score"]), .9525741268224334)
for seed in range(3):
    rng = np.random.default_rng(seed)
    observations = rng.normal(size=(16, 2))*[5, 2]+[40, 20]
    responses = (observations[:, 0] - 2*observations[:, 1] > 0).astype(int)
    fitted = make_pipeline(StandardScaler(), LogisticRegression()).fit(observations, responses)
    scale, clf = fitted.steps[0][1], fitted.steps[1][1]
    raw_w = clf.coef_[0] / scale.scale_
    raw_b = clf.intercept_[0] - raw_w @ scale.mean_
    np.testing.assert_allclose(fitted.decision_function(observations), observations @ raw_w + raw_b,
                               atol=1e-13)

# Feature-wise indicators remain additive. Cross-products add joint states.
np.testing.assert_array_equal(scope["bin_encoded"],
    [[1, 0, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 0, 1]])
np.testing.assert_allclose(scope["additive_model"].decision_function(scope["bin_encoded"]), 0)
np.testing.assert_array_equal(scope["joint_model"].predict(scope["bin_corners"]), scope["bin_labels"])
joint_columns = scope["joint_model"][:-1].transform(scope["bin_corners"])
assert joint_columns.shape == (4, 10)
# Every additive weight vector obeys the diagonal sum identity; individual
# cross-products can violate it and isolate either positive corner.
for seed in range(20):
    coeff = np.random.default_rng(seed).normal(size=4)
    values = scope["bin_encoded"] @ coeff + .7
    np.testing.assert_allclose(values[0]+values[3], values[1]+values[2], atol=1e-13)
np.testing.assert_array_equal(scope["bin_encoded"][:, 0]*scope["bin_encoded"][:, 3], [0, 1, 0, 0])
np.testing.assert_array_equal(scope["bin_encoded"][:, 1]*scope["bin_encoded"][:, 2], [0, 0, 1, 0])
X, y, beta = scope["X"], scope["y"], scope["beta"]
np.testing.assert_allclose(X.T @ X, [[3, 9], [9, 29]])
np.testing.assert_allclose(X.T @ y, [10, 33])
np.testing.assert_allclose(scope["prediction"], [11/6, 10/3, 29/6])
np.testing.assert_allclose([sum(scope["residual"]**2), np.mean(scope["residual"]**2)],
                           [1/6, 1/18])
reg = LinearRegression().fit(scope["x"][:, None], y)
np.testing.assert_allclose([reg.intercept_, reg.coef_[0]], beta)
assert np.linalg.matrix_rank(X) == 2
np.testing.assert_allclose(np.linalg.cond(X.T @ X), np.linalg.cond(X)**2, rtol=1e-12)
assert np.linalg.eigvalsh(2*X.T@X).min() > 0
# Finite-difference check away from the solution.
theta = np.array([.2, -.3])
f = lambda v: np.sum((X@v-y)**2)
numeric = []
for j in range(2):
    delta = np.eye(2)[j]*1e-5
    numeric.append((f(theta+delta)-f(theta-delta))/(2e-5))
np.testing.assert_allclose(numeric, 2*X.T@(X@theta-y), atol=1e-8)
# The direction, not the gradient, increases a coefficient for positive x*r.
assert (X[:, 1] @ y) > 0
assert (-.01 * (2*X.T@(X@np.zeros(2)-y)))[1] > 0

# Rank deficiency changes identifiability, not the fitted projection.
u = np.array([1., 2., 3.])
A = np.column_stack([u, 2*u])
np.testing.assert_allclose(A @ [3., 0.], A @ [1., 1.])
assert np.linalg.matrix_rank(A) == 1
np.testing.assert_allclose(np.linalg.lstsq(A, 3*u, rcond=None)[0], [.6, 1.2])
np.testing.assert_allclose(scope["minimum_norm"], [.6, 1.2])
assert scope["matrix_rank"] == 1 and scope["residual_sums"].size == 0
np.testing.assert_allclose(np.sum(scope["minimum_norm"]**2), 1.8)
on_span = np.array([2., 4.])
off_span = np.array([1., 0.])
alternatives = np.array([[3., 0.], [1., 1.], [.6, 1.2]])
np.testing.assert_allclose(alternatives @ on_span, [6., 6., 6.])
np.testing.assert_allclose(alternatives @ off_span, [3., 1., .6])
# The empty residuals result is a rank/shape convention, not a zero-error flag.
noisy_target = 3*u + np.array([1., -1., 0.])
noisy_fit, empty_residuals, rank_deficient, _ = np.linalg.lstsq(
    A, noisy_target, rcond=None
)
assert empty_residuals.size == 0 and rank_deficient == 1
assert np.sum((noisy_target-A@noisy_fit)**2) > 1
# In the preceding pipeline, both complete one-hot columns sum to the intercept.
one_hot = np.array([[1.,0.], [0.,1.], [0.,1.], [1.,0.]])
with_intercept = np.column_stack([np.ones(4), one_hot])
assert np.linalg.matrix_rank(with_intercept) == 2
np.testing.assert_allclose(with_intercept @ [1., -1., -1.], np.zeros(4))

# Odds, thresholds and the published one-observation logistic update.
np.testing.assert_allclose(
    [scope["logit"], scope["probability"], scope["probability"]/(1-scope["probability"])],
    [np.log(2), 2/3, 2]
)
np.testing.assert_allclose(scope["gradient"], [-2/3, -1/3])
np.testing.assert_allclose(scope["logit_next"]-scope["logit"], .6)
np.testing.assert_allclose(expit(scope["logit_next"]), .7846794057566)
np.testing.assert_allclose([expit(2*np.log(2)), np.exp(2*np.log(2))], [.8, 4])
assert np.log(2) < np.log(.7/.3) < np.log(4)
np.testing.assert_allclose([-np.log(.8), -np.log(.2)], [.22314355131421, 1.6094379124341])
# Finite-difference check of binary loss wrt weights and intercept.
x = np.array([2., 1.])
t = np.array([np.log(2), -np.log(2), 0.])
def logistic_loss(v):
    s = x@v[:2]+v[2]
    return np.logaddexp(0, s)-s
for j in range(3):
    delta = np.eye(3)[j]*1e-5
    finite = (logistic_loss(t+delta)-logistic_loss(t-delta))/(2e-5)
    np.testing.assert_allclose(finite, [-2/3, -1/3, -1/3][j], atol=1e-9)
separable = [2*np.logaddexp(0, -w) for w in [0., 1., 5., 10.]]
assert all(a>b>0 for a,b in zip(separable, separable[1:]))
# Linear boundary in original coordinates, including the sign.
w, b = np.array([2., -3.]), .7
x0 = 1.2
x1 = -w[0]/w[1]*x0-b/w[1]
assert abs(w@[x0, x1]+b) < 1e-12

# Multiclass probability, gradient, shift invariance, stable large logits.
s = scope["scores"]
np.testing.assert_allclose(softmax(s), [4/7, 2/7, 1/7])
np.testing.assert_allclose(scope["class_loss"], np.log(7))
np.testing.assert_allclose(softmax(s+10000), softmax(s), atol=1e-12)
loss = lambda logits: np.logaddexp.reduce(logits)-logits[2]
for j in range(3):
    d = np.eye(3)[j]*1e-5
    np.testing.assert_allclose((loss(s+d)-loss(s-d))/(2e-5),
                               scope["gradient_scores"][j], atol=1e-10)

# XOR requires an interaction: additive scores have equal diagonal sums.
corners = np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
labels = np.array([0,1,1,0])
np.testing.assert_array_equal((-np.prod(corners,axis=1)>0).astype(int), labels)
for seed in range(10):
    rng = np.random.default_rng(seed)
    h, g = rng.normal(size=2), rng.normal(size=2)
    scores = np.array([h[0]+g[0], h[0]+g[1], h[1]+g[0], h[1]+g[1]])
    np.testing.assert_allclose(scores[0]+scores[3], scores[1]+scores[2])
poly_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LogisticRegression(C=10)
).fit(corners, labels)
np.testing.assert_array_equal(poly_model.predict(corners), labels)

# Centered ridge, intercept exclusion and scalar L1 threshold.
z = (scope["area"]-60)/20
for alpha, expected in [(0.,1.5), (2.,.75), (18.,.15)]:
    fit = Ridge(alpha=alpha).fit(z[:,None], y)
    np.testing.assert_allclose([fit.intercept_, fit.coef_[0]], [10/3, expected])
    D = np.diag([0.,1.])
    augmented = np.column_stack([np.ones(3), z])
    beta_r = np.linalg.solve(augmented.T@augmented+alpha*D, augmented.T@y)
    np.testing.assert_allclose(beta_r, [10/3, expected])
G = np.array([[1., .9], [.9, 1.]])
v = np.array([.9, 1.])
np.testing.assert_allclose(np.linalg.solve(G,v), [0,1], atol=1e-12)
shrunk = np.linalg.solve(G+np.eye(2), v)
np.testing.assert_allclose(shrunk, [.282131661442, .373040752351], atol=1e-12)
assert shrunk[0] > 0 and np.linalg.norm(shrunk) < 1
for gamma in [0.,2.,6.,10.]:
    optimum = max(1.5-gamma/4,0)
    grid = np.linspace(-3,3,12001)
    objective = lambda w: np.sum((y-(10/3+w*z))**2,axis=0)+gamma*abs(w)
    costs = np.array([objective(w) for w in grid])
    assert objective(optimum) <= costs.min()+1e-12
np.testing.assert_allclose(Lasso(alpha=1/3).fit(z[:,None], y).coef_, [1.])
for gamma in [6., 8.]:
    assert -6 - gamma < 0 <= -6 + gamma
    assert Lasso(alpha=gamma/(2*len(y))).fit(z[:,None], y).coef_[0] == 0
assert (1.5/100)**2 == 1.5**2/10000

# An inner RidgeCV after scaling cannot refit that earlier scaler per fold.
class RecordingScaler(StandardScaler):
    means = []
    def fit(self, X, y=None, **kwargs):
        super().fit(X, y, **kwargs)
        type(self).means.append(float(self.mean_[0]))
        return self
data = np.array([0.,1.,2.,100.,101.,102.])[:,None]
targets = 2*data.ravel()+1
cv = KFold(2)
RecordingScaler.means.clear()
make_pipeline(
    RecordingScaler(), RidgeCV(alphas=[.1,1.],cv=cv)
).fit(data, targets)
assert RecordingScaler.means == [51.]
RecordingScaler.means.clear()
GridSearchCV(
    make_pipeline(RecordingScaler(),Ridge()),
    {"ridge__alpha":[.1,1.]}, cv=cv, scoring="neg_mean_squared_error"
).fit(data,targets)
np.testing.assert_allclose(RecordingScaler.means, [101.,1.,101.,1.,51.])
assert len(re.findall(r"!\[\[", chapter_text)) == 18
print("PASS: 6 published blocks, standardized/raw score equivalence, additive bins/joint features, rank-deficient predictions and residuals, OLS, logistic/softmax gradients, multiclass and multilabel outputs, recovered OVR figure labels, XOR, ridge and exact Lasso zeros, inner-fold isolation, 18 figures")
print("chapter sha256:", hashlib.sha256(CHAPTER.read_bytes()).hexdigest())
