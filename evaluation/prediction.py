"""Matched prediction tests with equal task or equal participant weighting."""
from numerics import COLUMNS, ONE, ROWS, TWO, ZERO
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import BernoulliNB, ComplementNB, GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from framework import survey_fields
from stages.borrowing import availability, eligible
from stages.choice import features, indicators, ordered_scores
from surveys import SURVEYS


def panel(seed=None):
    return {
        "LR": LogisticRegression(), "LDA": LinearDiscriminantAnalysis(),
        "QDA": QuadraticDiscriminantAnalysis(), "Ridge": RidgeClassifier(),
        "SGD": SGDClassifier(random_state=seed), "GaussianNB": GaussianNB(),
        "BernoulliNB": BernoulliNB(), "ComplementNB": ComplementNB(),
        "LinearSVC": LinearSVC(random_state=seed), "RBF_SVM": SVC(kernel="rbf"),
        "Poly_SVM": SVC(kernel="poly"), "DT": DecisionTreeClassifier(random_state=seed),
        "ExtraTree": ExtraTreeClassifier(random_state=seed), "RF": RandomForestClassifier(random_state=seed),
        "ExtraTrees": ExtraTreesClassifier(random_state=seed), "Bagging": BaggingClassifier(random_state=seed),
        "AdaBoost": AdaBoostClassifier(random_state=seed), "MLP": MLPClassifier(random_state=seed),
        "PassiveAgg": PassiveAggressiveClassifier(random_state=seed),
    }


PREDICTORS = tuple(panel())


def predict(name, train, test, *, folds, seed=None, settings=None):
    """Fit each model separately. Calibrate decision margins using training folds only."""
    s = SURVEYS[name]
    fields = survey_fields(name)
    train = train.loc[eligible(train, s), fields]
    x, z = features(s, train, test[fields])
    y = train[s["choice"]].to_numpy()
    mask = availability(test, s).to_numpy()
    keep = x.std(axis=ROWS) > ZERO
    output = []
    for label, model in panel(seed).items():
        scaler = MinMaxScaler(clip=True) if label == "ComplementNB" else StandardScaler()
        a, b = scaler.fit_transform(x[:, keep]), scaler.transform(z[:, keep])
        if label == "QDA":
            # Estimate shrinkage from within-class variation when survey indicators are collinear.
            shrinkage = np.mean([ledoit_wolf_shrinkage(a[y == m]) for m in np.unique(y)])
            model.set_params(reg_param=shrinkage)
        model.set_params(**(settings or {}).get(label, {}))
        if not hasattr(model, "predict_proba"):
            model = CalibratedClassifierCV(model, cv=folds)
        model.fit(a, y)
        output.append(ordered_scores(model, b, s["options"], mask))
    return np.stack(output)


def common_participants(test_ids, exposed_missing, exposed_repaired):
    """Exposure includes fitting, validation, donor choice use and calibration in either arm."""
    return set(test_ids).difference(exposed_missing, exposed_repaired)


def metrics(truth, predictions, weights):
    """Compute each model's scores over the full survey class set."""
    weights = np.array(weights, dtype=float, copy=True)
    weights /= weights.sum()
    hit = np.eye(truth.shape[COLUMNS])[predictions.argmax(axis=-ONE)]
    actual = weights @ truth
    predicted = np.einsum("i,mij->mj", weights, hit)
    true_positive = np.einsum("i,ij,mij->mj", weights, truth, hit)

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b > ZERO)

    chosen = np.einsum("ij,mij->mi", truth, predictions)
    return pd.DataFrame({
        "macro_f1": ratio(TWO * true_positive, actual + predicted).mean(axis=COLUMNS),
        "accuracy": true_positive.sum(axis=COLUMNS),
        "macro_recall": ratio(true_positive, actual).mean(axis=COLUMNS),
        "log_loss": -np.log(np.maximum(chosen, np.finfo(float).tiny)) @ weights,
    }, index=PREDICTORS)


def matched(name, missing, repaired, test, participants, exposed_missing, exposed_repaired,
            *, folds, seed=None, settings=None, benchmark=None):
    """Use one fixed test order. Participant IDs must be linked locally before sampling."""
    s = SURVEYS[name]
    ids = np.asarray(participants)
    if ids.shape != (len(test),) or pd.isna(ids).any():
        raise ValueError("Supply one linked participant ID per test task.")
    valid = eligible(test, s).to_numpy()
    test, ids = test.loc[valid], ids[valid]
    truth = indicators(s, test)
    arms = {"missing": missing, "repaired": repaired}
    if benchmark is not None:
        arms["benchmark"] = benchmark
    saved = {arm: predict(name, train, test, folds=folds, seed=seed, settings=settings)
             for arm, train in arms.items()}
    common = common_participants(ids, exposed_missing, exposed_repaired)
    keep = np.array([i in common for i in ids])
    if not keep.any():
        raise ValueError("No test participant remains after excluding observed-choice exposure.")
    codes, _ = pd.factorize(ids[keep])
    counts = np.bincount(codes)
    scores = {}
    for arm, p in saved.items():
        scores["fixed", "task", arm] = metrics(truth, p, np.ones(len(test)))
        scores["unexposed", "task", arm] = metrics(truth[keep], p[:, keep], np.ones(len(codes)))
        scores["unexposed", "participant", arm] = metrics(truth[keep], p[:, keep], ONE / counts[codes])
    table = pd.concat(scores, names=["subset", "weight", "arm", "model"])
    paired = dict(ids=ids[keep], tasks=test.index[keep], truth=truth[keep],
                  missing=saved["missing"][:, keep], repaired=saved["repaired"][:, keep])
    return table, paired


def paired_gain(missing, repaired):
    """Positive values indicate improvement for every metric in Supplementary Table 10A."""
    gain = repaired - missing
    gain["log_loss"] = missing["log_loss"] - repaired["log_loss"]
    return gain


def paired_interval(designs, *, draws, coverage, equal_participants, seed=None):
    """Compute gains within each paired participant draw before averaging and taking quantiles."""
    rng = np.random.default_rng(seed)
    changes = []
    for d in designs:
        codes, people = pd.factorize(d["ids"])
        size = np.bincount(codes)
        deltas = []
        for _ in range(draws):
            multiplicity = np.bincount(rng.choice(len(people), len(people)), minlength=len(people))
            w = (multiplicity / size if equal_participants else multiplicity)[codes]
            after = metrics(d["truth"], d["repaired"], w.copy())
            before = metrics(d["truth"], d["missing"], w.copy())
            deltas.append(paired_gain(before, after).mean())
        changes.append(pd.DataFrame(deltas))
    tail = (ONE - coverage) / TWO
    return (sum(changes) / len(changes)).quantile([tail, ONE - tail])
