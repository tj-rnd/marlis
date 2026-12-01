"""November broad noise-profile fitter and initialization routine."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def fit_power(magnitudes, floor, valid_mask=None):
    # Independent circular-Gaussian bins give exponential power observations.
    # Use this as a working likelihood; do not infer uncertainties from it.
    import numpy as np
    from scipy.optimize import minimize
    power=np.mean(magnitudes**2,axis=0)
    scale=float(power.mean());y=power/scale
    x=np.linspace(-1,1,len(y))
    valid=np.ones(len(y),bool) if valid_mask is None else np.asarray(valid_mask,dtype=bool)
    def model(theta,grid=x):
        a,c,g=theta[:3];b=theta[3] if floor else 0.
        return b+a/(1+((grid-c)/g)**2)
    def loss(theta):
        p=model(theta)
        return float(np.mean((np.log(p)+y/p)[valid]))
    bounds=[(1e-7,100.),(-5.,5.),(.01,20.)]+([(0.,20.)] if floor else [])
    fits=[]
    for c in [-1.,0.,1.]:
        for g in [.25,1.,4.]:
            initial=[max(float(y.max()-y.min()),.3) if floor else float(y.max()),c,g]
            if floor:initial+=[float(y.min())*.8]
            r=minimize(loss,initial,method='L-BFGS-B',bounds=bounds)
            if np.isfinite(r.fun):fits.append(r)
    best=min(fits,key=lambda r:r.fun);theta=best.x
    predicted=scale*model(theta)
    mean_magnitude=np.sqrt(np.pi)/2*np.sqrt(predicted)
    residual=power/predicted-1
    boundary=any(abs(v-lo)<1e-4 or abs(v-hi)<1e-4 for v,(lo,hi) in zip(theta,bounds))
    return {'power':predicted.tolist(),'expected_mean_magnitude':mean_magnitude.tolist(),
            'amplitude_power':float(theta[0]*scale),'center_normalized':float(theta[1]),
            'power_hwhm_normalized':float(theta[2]),'flat_noise_power':float(theta[3]*scale) if floor else 0.,
            'working_negative_log_likelihood':float(best.fun),
            'relative_power_residual_rms':float(np.sqrt(np.mean(residual**2))),
            'optimizer_success':bool(best.success),'parameter_at_search_bound':boundary,
            'fit_is_diagnostic_only':True}

def _fit(magnitudes, excluded):
    observed = np.mean(magnitudes**2, axis=0)
    x = np.linspace(-1, 1, len(observed))
    use = np.ones(len(x), dtype=bool)
    use[excluded] = False
    scale = observed[use].mean()
    base = fit_power(magnitudes, True, use)

    def model(theta):
        a, c, g, b, cut, w = theta
        return (b + a / (1 + ((x-c)/g)**2)) * expit((x+cut)/w) * expit((cut-x)/w)

    def loss(theta):
        power = np.maximum(model(theta)[use], 1e-12)
        return np.mean(np.log(power) + observed[use] / (scale * power))

    bounds = [(1e-7, 100), (-5, 5), (.01, 20), (0, 20), (.75, 1.8), (.005, .20)]
    solutions = []
    for center, width in [(base['center_normalized'], base['power_hwhm_normalized']), (0, .5), (0, 1.5)]:
        for cut, edge_width in [(1.05, .04), (1.15, .10), (1.5, .03)]:
            start = [base['amplitude_power']/scale, center, width, base['flat_noise_power']/scale, cut, edge_width]
            result = minimize(loss, start, bounds=bounds, method='L-BFGS-B', options={'ftol': 1e-12})
            if result.success and np.isfinite(result.fun):
                solutions.append(result)
    if not solutions:
        raise ValueError('Noise-profile optimization failed; inspect measurements and exclusions')
    result = min(solutions, key=lambda solution: solution.fun)
    a, c, g, b, cut, w = result.x
    return dict(amplitude_power=a*scale, center_normalized=c, power_hwhm_normalized=g,
                flat_noise_power=b*scale, edge_cutoff=cut, edge_width=w,
                excluded_from_fit_bins_zero_based=list(excluded), power=(scale*model(result.x)).tolist(),
                optimizer_success=bool(result.success), optimizer_message=str(result.message),
                working_negative_log_likelihood=float(result.fun),
                parameter_at_search_bound=bool(any(abs(v-lo)<1e-4 or abs(v-hi)<1e-4 for v,(lo,hi) in zip(result.x,bounds))),
                relative_power_residual_rms=float(np.sqrt(np.mean((observed[use]/(scale*model(result.x)[use])-1)**2))))


def fit_profile(magnitudes, *, excluded_bins=()):
    """Validated wrapper around the unchanged November model/initialization.

    SciPy is imported only through calibrate_noise. The working likelihood is
    diagnostic; correlated samples do not justify inferred parameter errors.
    """
    values = np.asarray(magnitudes)
    if (values.ndim != 2 or min(values.shape) < 1 or values.shape[1] < 16 or
            values.dtype.kind not in 'fiu' or not np.isfinite(values).all() or np.any(values < 0)):
        raise ValueError('Expected finite nonnegative measurement magnitudes, at least 16 readout bins')
    if (not isinstance(excluded_bins, tuple) or len(set(excluded_bins)) != len(excluded_bins) or
            any(type(i) is not int or not 0 <= i < values.shape[1] for i in excluded_bins) or
            values.shape[1]-len(excluded_bins) < 16):
        raise ValueError('Excluded bins must be unique valid indices leaving at least 16 fit bins')
    included = np.ones(values.shape[1], bool)
    included[list(excluded_bins)] = False
    if not np.isfinite(np.mean(values[:,included]**2)) or not np.mean(values[:,included]**2) > 0:
        raise ValueError('Noise power must be finite and positive')
    result = _fit(values, list(excluded_bins))
    power = np.asarray(result['power'])
    if not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError('Noise fit must yield positive finite power')
    result['expected_mean_magnitude'] = (np.sqrt(np.pi)/2*np.sqrt(power)).tolist()
    result['model'] = 'Lorentzian power + floor, symmetric sigmoid edge rolloff; November transfer'
    return result
