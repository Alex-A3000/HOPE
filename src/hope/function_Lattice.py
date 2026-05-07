# -*- coding: utf-8 -*-
"""
Faster compatibility layer based on function_kaon.py.

Usage:
    import function_Lattice as tb

Most legacy helpers are re-exported from function_kaon.py. The expensive fit
helpers are replaced here with faster versions while keeping the same return
shape and the same Pair-style attributes.
"""

from hope.function_kaon import *  # noqa: F401,F403 - intentional compatibility export

import math
import sys
import time

import numpy as np
import scipy.optimize as opt
from scipy.linalg import pinv
from sklearn.covariance import LedoitWolf, OAS


def progress_bar(progress, total, length=40):
    if progress is None or total is None or total <= 0:
        return
    progress = progress + 1
    percent = 100 * (progress / float(total))
    filled = int(length * progress // total)
    bar = "#" * filled + "-" * (length - filled)
    sys.stdout.write(f"\r|{bar}| {percent:.2f}%")
    sys.stdout.flush()
    if percent >= 100:
        print(" done")


def minimize_to_curve_fit(bounds_minimize):
    lower_bounds, upper_bounds = zip(*bounds_minimize)
    return list(lower_bounds), list(upper_bounds)


def _as_float_array(values):
    values = np.real_if_close(np.asarray(values), tol=1000)
    return np.asarray(values.real, dtype=float)


def _prepare_fit_arrays(x, meandata, bootsdata):
    x = np.asarray(x)
    meandata = _as_float_array(meandata)
    bootsdata = _as_float_array(bootsdata)
    if bootsdata.ndim != 2:
        raise ValueError("bootsdata must have shape [ndata, nboot].")
    return x, meandata, bootsdata


def _covariance_from_boots(bootsdata, shrinkage=0):
    bootsdata_T = bootsdata.T

    if shrinkage == "LW":
        estimator = LedoitWolf().fit(bootsdata_T)
        cov_matrix = estimator.covariance_
        lambdas = estimator.shrinkage_
    elif shrinkage == "OAS":
        estimator = OAS().fit(bootsdata_T)
        cov_matrix = estimator.covariance_
        lambdas = estimator.shrinkage_
    else:
        sample_cov = np.atleast_2d(np.cov(bootsdata_T, rowvar=False))
        target = np.trace(sample_cov) / sample_cov.shape[0] * np.eye(sample_cov.shape[0])
        lambdas = shrinkage
        cov_matrix = (1 - lambdas) * sample_cov + lambdas * target

    inv_cov_matrix = pinv(cov_matrix)
    return cov_matrix, inv_cov_matrix, lambdas


def _chi_square(fun, x, target, inv_cov_matrix, params):
    residuals = target - _as_float_array(fun(x, *params))
    value = residuals @ inv_cov_matrix @ residuals.T
    return float(np.real_if_close(value))


def _fit_with_curve_fit(fun, x, y, cov_matrix, p0, bounds, maxfev, shows):
    try:
        x0, _ = opt.curve_fit(
            fun,
            x,
            y,
            p0=p0,
            sigma=cov_matrix,
            maxfev=int(maxfev),
            bounds=minimize_to_curve_fit(bounds),
        )
        if shows:
            print(f"curve fit initial search: {x0}")
        return _as_float_array(x0)
    except Exception as exc:
        if shows:
            print(f"curve fit failed: {exc}")
        return _as_float_array(p0)


def _minimize_chi(chisqfun, start, bounds, tol, maxfev, method):
    start = _as_float_array(start)
    npar = len(start)

    if npar == 1:
        lo, hi = bounds[0]
        if np.isfinite(lo) and np.isfinite(hi):
            result = opt.minimize_scalar(
                lambda z: chisqfun([z]),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": tol, "maxiter": int(maxfev)},
            )
            return np.array([result.x], dtype=float), float(result.fun), result

    chosen_method = method
    if chosen_method in (None, "auto"):
        finite_bounds = all(np.isfinite(lo) and np.isfinite(hi) for lo, hi in bounds)
        chosen_method = "L-BFGS-B" if finite_bounds else "Powell"

    result = opt.minimize(
        chisqfun,
        start,
        method=chosen_method,
        tol=tol,
        bounds=bounds,
        options={"maxiter": int(maxfev)},
    )
    return _as_float_array(result.x), float(result.fun), result


def Fit_cov(
    fun,
    x,
    meandata,
    bootsdata,
    boots=True,
    mini=True,
    shrinkage=0,
    tol=1e-5,
    p0=[1e-5],
    maxfev=1e5,
    bounds=[(-np.inf, np.inf)],
    x0=None,
    bsteps=None,
    Method="auto",
    shows=False,
    use_curve_fit_init=False,
    bootstrap_start="main",
):
    """
    Faster drop-in replacement for function_kaon.Fit_cov.

    Speed changes versus the original:
    - skips the expensive curve_fit initial search by default;
    - uses bounded minimize_scalar for one-parameter fits;
    - uses the main fit result as the bootstrap starting point by default;
    - suppresses progress printing by default.

    Pass use_curve_fit_init=True and Method='Nelder-Mead' for behavior closer
    to the original routine.
    """

    x, meandata, bootsdata = _prepare_fit_arrays(x, meandata, bootsdata)
    p0 = _as_float_array(p0)
    bounds = list(bounds)
    cov_matrix, inv_cov_matrix, lambdas = _covariance_from_boots(bootsdata, shrinkage)

    if x0 is None:
        if use_curve_fit_init:
            x0 = _fit_with_curve_fit(fun, x, meandata, cov_matrix, p0, bounds, maxfev, shows)
        else:
            x0 = p0.copy()
    else:
        x0 = _as_float_array(x0)

    def main_chisq(params):
        return _chi_square(fun, x, meandata, inv_cov_matrix, params)

    if mini:
        main_result, main_chisq_value, opt_result = _minimize_chi(
            main_chisq, x0, bounds, tol, maxfev, Method
        )
    else:
        main_result = x0
        main_chisq_value = main_chisq(main_result)
        opt_result = None

    dof = max(len(meandata) - len(main_result), 1)
    main_chi_square = main_chisq_value / dof

    if shows:
        print(f"main result: {main_result}")
        print(f"chi square: {main_chi_square}")

    boot_results = []
    boot_chis = []
    if boots:
        nboot = bootsdata.shape[1]
        if bsteps is None:
            bsteps = nboot
        bsteps = min(int(bsteps), nboot)
        start = main_result if bootstrap_start == "main" else x0

        for i in range(bsteps):
            target = bootsdata[:, i]

            def boot_chisq(params, target=target):
                return _chi_square(fun, x, target, inv_cov_matrix, params)

            if mini:
                result_i, chi_i, _ = _minimize_chi(boot_chisq, start, bounds, tol, maxfev, Method)
            else:
                if use_curve_fit_init:
                    result_i = _fit_with_curve_fit(fun, x, target, cov_matrix, p0, bounds, maxfev, False)
                    chi_i = boot_chisq(result_i)
                else:
                    result_i = start.copy()
                    chi_i = boot_chisq(result_i)

            boot_results.append(result_i)
            boot_chis.append(chi_i / dof)
            if shows:
                progress_bar(i, bsteps)

        if shows:
            print(f"erro: {Bootstrap_erro(np.array(boot_results))}")
            print("fin")

    return Pair(
        res=main_result,
        chi=main_chi_square,
        chi_aic=main_chi_square * dof,
        boots_res=np.array(boot_results),
        boots_chi=boot_chis,
        x0=x0,
        x=x,
        lambdas=lambdas,
        cov=cov_matrix,
        inv_cov=inv_cov_matrix,
        optimizer=opt_result,
    )


def Fit_cov_AIC(
    fun,
    x,
    meandata,
    bootsdata,
    boots=True,
    mini=True,
    shrinkage=0,
    tol=1e-5,
    p0=[1e-5],
    maxfev=1e5,
    bounds=[(-np.inf, np.inf)],
    x0=None,
    bsteps=None,
    Method="auto",
    shows=True,
    min_subset_size=None,
    use_curve_fit_init=False,
):
    x = np.asarray(x)
    meandata = _as_float_array(meandata)
    bootsdata = _as_float_array(bootsdata)
    num_points = len(x)

    if min_subset_size is None:
        min_subset_size = len(p0) + 1

    all_AIC = []
    all_chi_square = []
    all_results = []
    subsets_to_fit = []

    if shows:
        print("Start fitting")
    start_time = time.time()

    ranges = range(0, num_points - min_subset_size + 1)
    for start in ranges:
        if shows:
            progress_bar(start, len(ranges))
        for end in range(start + min_subset_size - 1, num_points):
            subset = list(range(start, end + 1))
            subsets_to_fit.append(subset)
            fit = Fit_cov(
                fun,
                x[subset],
                meandata[subset],
                bootsdata[subset, :],
                boots=False,
                mini=mini,
                shrinkage=shrinkage,
                tol=tol,
                p0=p0,
                maxfev=maxfev,
                bounds=bounds,
                x0=x0,
                Method=Method,
                shows=False,
                use_curve_fit_init=use_curve_fit_init,
            )
            all_chi_square.append(fit.chi)
            all_AIC.append(Akaike_Information_Criterion(fit, len(x[subset]) - len(fit.res)))
            all_results.append(fit.res)

    if shows:
        print(f"execution time: {time.time() - start_time} seconds")

    best_idx = int(np.argmax(all_AIC))
    best_subset = subsets_to_fit[best_idx]
    best_range = x[best_subset]

    if shows:
        print(f"AIC range: {best_range[0]} to {best_range[-1]}")

    best_fit = Fit_cov(
        fun,
        x[best_subset],
        meandata[best_subset],
        bootsdata[best_subset, :],
        boots=boots,
        mini=mini,
        shrinkage=shrinkage,
        tol=tol,
        p0=p0,
        maxfev=maxfev,
        bounds=bounds,
        x0=x0,
        Method=Method,
        shows=shows,
        bsteps=bsteps,
        use_curve_fit_init=use_curve_fit_init,
    )

    return Pair(
        AIC=all_AIC[best_idx],
        chi=best_fit.chi,
        subset=best_subset,
        best_range=(best_range[0], best_range[-1]),
        res=best_fit.res,
        boots_res=best_fit.boots_res,
        best_fit=best_fit,
        all_results=all_results,
        all_chi_square=all_chi_square,
        all_AIC=all_AIC,
        all_subsets=subsets_to_fit,
    )


def Bootstrap_erro(data, conf_axi=0):
    data = np.moveaxis(np.asarray(data), conf_axi, 0)
    if data.shape[0] == 0:
        return np.nan

    sorted_data = np.sort(data, axis=0)
    nboot = sorted_data.shape[0]
    hi = min(math.ceil(nboot * (0.5 + 0.341344746)), nboot - 1)
    lo = min(math.ceil(nboot * (0.5 - 0.341344746)), nboot - 1)
    err = 0.5 * (sorted_data[hi] - sorted_data[lo])
    return np.squeeze(np.moveaxis(err[np.newaxis, ...], 0, conf_axi), axis=conf_axi)
