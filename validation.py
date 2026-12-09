"""Distribution recovery, MNL interpretation, matched prediction and structural audits."""
from numerics import COLUMNS, ONE, TWO, ZERO
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.special import logsumexp
from scipy.stats import norm, spearmanr
from scipy.constants import hour, minute
from numerics import total_variation

from evaluation.prediction import PREDICTORS, common_participants, matched, paired_interval
from evaluation.structural import choice_share_audit, fixed_design, fixed_designs, in_group
from stages.alignment import correlation
from stages.borrowing import eligible
from stages.choice import design, fit_mnl, indicators, probabilities
from surveys import SURVEYS


def distribution(name, reference, sample):
    fields = list(SURVEYS[name]["profile"])
    tvd, jsd, squared = [], [], []
    for field in fields:
        p, q = [d[field].value_counts(normalize=True) for d in (reference, sample)]
        p, q = p.align(q, fill_value=ZERO)
        tvd.append(total_variation(p, q))
        jsd.append(np.square(jensenshannon(p, q, base=TWO)))
        squared.append(np.sum(np.square(p - q)))
    ref, observed = [correlation(d[fields].to_numpy(float)) for d in (reference, sample)]
    dependence = np.linalg.norm(ref - observed, ord="fro")
    marginal = np.sqrt(sum(squared))
    return dict(mean_tvd=np.mean(tvd), mean_jsd=np.mean(jsd), marginal_loss=marginal,
                dependence_loss=dependence, total_loss=marginal + dependence)


def interpretation(name, train, test):
    """Measure signed changes in test probability error after removing each coefficient."""
    s = SURVEYS[name]
    train, test = [d.loc[eligible(d, s)] for d in (train, test)]
    beta = fit_mnl(s, train)
    x, mask = design(s, train)
    u = x @ beta.to_numpy()
    log_fit = ((u * indicators(s, train)).sum(axis=COLUMNS)
               - logsumexp(np.where(mask, u, -np.inf), axis=COLUMNS)).sum()
    log_null = -np.log(mask.sum(axis=COLUMNS)).sum()
    fitted = probabilities(x, mask, beta.to_numpy())
    centered = x - np.einsum("ij,ijk->ik", fitted, x)[:, None, :]
    information = np.einsum("ij,ijk,ijl->kl", fitted, centered, centered)
    if np.linalg.matrix_rank(information) == len(beta):
        se = np.sqrt(np.diag(np.linalg.inv(information)))
        p_values = TWO * norm.sf(abs(beta.to_numpy() / se))
    else:
        p_values = np.full(len(beta), np.nan)
    x, mask = design(s, test)
    y = indicators(s, test)
    p = probabilities(x, mask, beta.to_numpy())
    error = np.abs(y - p).mean()
    importance = {}
    for term in beta.index:
        reduced = beta.copy()
        reduced[term] = ZERO
        changed = probabilities(x, mask, reduced.to_numpy())
        importance[term] = np.abs(y - changed).mean() - error
    spec = s["value_of_time"]
    time, cost = spec["time"], spec["cost"]
    units = {"hour": hour, "minute": minute}[spec["period"]] / minute
    value = units * beta[time] / beta[cost] if beta[cost] else np.nan
    summary = dict(pseudo_r2=ONE - log_fit / log_null,
                   adjusted_r2=ONE - (log_fit - len(beta)) / log_null,
                   accuracy=np.mean(p.argmax(axis=COLUMNS) == y.argmax(axis=COLUMNS)),
                   probability_mae=error, value_of_time=value)
    return summary, pd.DataFrame({"coefficient": beta, "importance": pd.Series(importance), "p_value": p_values})


def random_design(name, reference, benchmark, missing, repaired, test, *, significance=None):
    """Evaluate one design. All three MNL fits use the same held-out tasks."""
    summary, terms = {}, {}
    for arm, sample in (("benchmark", benchmark), ("missing", missing), ("repaired", repaired)):
        scores, terms[arm] = interpretation(name, sample, test)
        base, fit = terms["benchmark"], terms[arm]
        summary[arm] = dict(
            **distribution(name, reference, sample), **scores,
            rank_agreement=spearmanr(base.importance, fit.importance).statistic,
            sign_agreement=np.mean(np.sign(base.coefficient) == np.sign(fit.coefficient)),
        )
        if significance is not None:
            valid = base.p_value.notna() & fit.p_value.notna()
            before = base.p_value < significance
            after = fit.p_value < significance
            summary[arm].update(estimable_terms=valid.sum(), lost=(valid & before & ~after).sum(),
                                gained=(valid & ~before & after).sum())
    return pd.DataFrame.from_dict(summary, orient="index"), pd.concat(terms, names=["arm", "term"])


def prediction_means(designs):
    """Average model scores within designs, then give each design equal weight."""
    levels = ["subset", "weight", "arm"]
    means = [table.groupby(level=levels).mean() for table in designs]
    return pd.concat(means).groupby(level=levels).mean()
