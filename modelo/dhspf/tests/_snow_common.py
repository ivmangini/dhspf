"""Synthetic meteorology (English units) with winters, for SNOW tests."""
import numpy as np

SNOW_PARAMS = dict(SHADE=0.3, SNOWCF=1.2, COVIND=2.0, RDCSN=0.15, TSNOW=32.0,
                   SNOEVP=0.1, CCFACT=1.0, MWATER=0.03, MGMELT=0.01, MELEV=1500.0,
                   KMELT=0.06, TBASE=32.0)
SNOW_INIT = dict(PACKF=0.0, PACKI=0.0, PACKW=0.0, PAKTMP=32.0, RDENPF=0.2,
                 DULL=0.0, COVINX=0.5, XLNMLT=0.0, SKYCLR=1.0)
SEASONS = (0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0)


def hourly_met(ndays, seed=0, start_doy=275):
    """Hourly met starting 1 Oct (doy 275). Returns dict + calendar flags."""
    rng = np.random.default_rng(seed)
    nh = ndays * 24
    h = np.arange(nh)
    doy = (start_doy + h / 24.0) % 365
    hour = h % 24
    tmean = 45.0 - 25.0 * np.cos(2 * np.pi * (doy - 15) / 365)   # degF
    tday = tmean + 8.0 * np.sin(np.pi * (hour - 9) / 12) + np.repeat(rng.normal(0, 6, ndays), 24)
    wetday = rng.random(ndays) < 0.33
    pday = np.where(wetday, rng.gamma(0.8, 0.45, ndays), 0.0)
    w = np.zeros(24); w[8:16] = 1 / 8
    prec = (pday[:, None] * w).ravel()
    dtmpg = tday - np.abs(rng.normal(4, 3, nh))
    dtmpg[prec > 0] = tday[prec > 0] - 0.5
    winmov = np.abs(rng.normal(6.0, 2.0, nh))                       # mi/hr
    solrad = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None) * (
        30.0 + 25.0 * np.sin(2 * np.pi * (doy - 80) / 365)) * (1 - 0.6 * (prec > 0))
    cloud = np.where(prec > 0, 9.0, rng.uniform(0, 6, nh))
    month = np.clip(((doy / 30.42).astype(int)), 0, 11)
    met = dict(AIRTMP=tday, PREC=prec, DTMPG=dtmpg, WINMOV=winmov, SOLRAD=solrad,
               CLOUD=cloud)
    cal = dict(HRFG=np.ones(nh, bool), HR6IND=hour < 6,
               SEASONS=np.array([SEASONS[m] for m in month], bool),
               DAYFG=hour == 0, PETINP=np.clip(solrad, 0, None) * 0.0004)
    return met, cal


def to_daily(met, cal):
    n = len(met['PREC']) // 24
    r = lambda a: a[: n * 24].reshape(n, 24)  # noqa: E731
    d = dict(AIRTMP=r(met['AIRTMP']).mean(1), PREC=r(met['PREC']).sum(1),
             DTMPG=r(met['DTMPG']).mean(1), WINMOV=r(met['WINMOV']).sum(1),
             SOLRAD=r(met['SOLRAD']).sum(1), CLOUD=r(met['CLOUD']).mean(1))
    c = dict(HRFG=np.ones(n, bool), HR6IND=np.ones(n, bool),  # HSP2 hoursval(max)
             SEASONS=r(cal['SEASONS'])[:, 0], DAYFG=np.ones(n, bool),
             PETINP=r(cal['PETINP']).sum(1))
    return d, c
