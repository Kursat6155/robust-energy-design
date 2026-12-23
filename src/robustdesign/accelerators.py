"""Optional compiled hourly dispatch kernels.

The package runs with pure NumPy. When the optional ``numba`` extra is
installed, two Numba kernels evaluate the same dispatch rules and return the
same values to floating-point round-off. The pure NumPy fallback in
``plant.py`` is used when ``numba`` is not installed or when
``ROBUSTDESIGN_BACKEND=numpy`` is set.
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - availability depends on the optional extra
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    njit = None  # type: ignore[assignment]
    prange = range  # type: ignore[assignment]
    NUMBA_AVAILABLE = False


if NUMBA_AVAILABLE:  # pragma: no cover - exercised when numba is installed

    @njit(cache=True, parallel=True)
    def kernel_costs(
        pvT,
        windT,
        codes,
        pv_coeff,
        wind_coeff,
        p_target,
        p_bat_max,
        eta,
        inv_eta,
        inv_sec,
        sec_eff,
        bat_mwh,
        el_mw,
        tank_kg,
        demand,
        p_bat_max_ac,
        hours,
    ):
        """Return unmet hydrogen, final battery energy and final tank mass."""
        n = codes.shape[0]
        unmet = np.zeros(n)
        e_out = np.zeros(n)
        h_out = np.zeros(n)
        for i in prange(n):
            c = codes[i]
            e = 0.0
            h = 0.0
            u = 0.0
            pc = pv_coeff[i]
            wc = wind_coeff[i]
            pt = p_target[i]
            pbm = p_bat_max[i]
            pba = p_bat_max_ac[i]
            et = eta[i]
            iet = inv_eta[i]
            isec = inv_sec[i]
            se = sec_eff[i]
            bm = bat_mwh[i]
            em = el_mw[i]
            tk = tank_kg[i]
            dem = demand[i]
            for t in range(hours):
                gen = pc * pvT[c, t] + wc * windT[c, t]
                pd = gen if gen < pt else pt
                surplus = gen - pd
                gap = pt - pd

                sc = surplus * et
                if sc > pba:
                    sc = pba
                head = bm - e
                if head < 0.0:
                    head = 0.0
                if sc > head:
                    sc = head
                e += sc
                surplus -= sc * iet

                pdis = gap if gap < pbm else pbm
                avail = et * e
                if pdis > avail:
                    pdis = avail
                e -= pdis * iet
                if e < 0.0:
                    e = 0.0

                headt = tk - h
                if headt < 0.0:
                    headt = 0.0
                headt *= se
                spare = em - pd
                pextra = surplus if surplus < spare else spare
                if pextra > headt:
                    pextra = headt
                if pextra < 0.0:
                    pextra = 0.0
                h += pextra * isec

                hel = (pd + pdis) * isec
                deficit = dem - hel
                if deficit < 0.0:
                    deficit = 0.0
                hout = deficit if deficit < h else h
                h -= hout
                u += deficit - hout
            unmet[i] = u
            e_out[i] = e
            h_out[i] = h
        return unmet, e_out, h_out

    @njit(cache=True)
    def kernel_balance(
        pvT,
        windT,
        codes,
        pv_coeff,
        wind_coeff,
        p_target,
        p_bat_max,
        eta,
        inv_eta,
        inv_sec,
        sec_eff,
        bat_mwh,
        el_mw,
        tank_kg,
        demand,
        p_bat_max_ac,
        hours,
    ):
        """Return totals used by the energy and mass balance tests."""
        n = codes.shape[0]
        unmet = np.zeros(n)
        e_out = np.zeros(n)
        h_out = np.zeros(n)
        gen_tot = np.zeros(n)
        charge_tot = np.zeros(n)
        direct_tot = np.zeros(n)
        extra_tot = np.zeros(n)
        dis_tot = np.zeros(n)
        curtail_tot = np.zeros(n)
        h_el_tot = np.zeros(n)
        h_extra_tot = np.zeros(n)
        h_out_tot = np.zeros(n)
        demand_tot = np.zeros(n)
        for i in range(n):
            c = codes[i]
            e = 0.0
            h = 0.0
            u = 0.0
            gsum = 0.0
            csum = 0.0
            dsum = 0.0
            esum = 0.0
            pdis_sum = 0.0
            cut_sum = 0.0
            hel_sum = 0.0
            hextra_sum = 0.0
            hout_sum = 0.0
            dem_sum = 0.0
            pc = pv_coeff[i]
            wc = wind_coeff[i]
            pt = p_target[i]
            pbm = p_bat_max[i]
            pba = p_bat_max_ac[i]
            et = eta[i]
            iet = inv_eta[i]
            isec = inv_sec[i]
            se = sec_eff[i]
            bm = bat_mwh[i]
            em = el_mw[i]
            tk = tank_kg[i]
            dem = demand[i]
            for t in range(hours):
                gen = pc * pvT[c, t] + wc * windT[c, t]
                pd = gen if gen < pt else pt
                surplus = gen - pd
                gap = pt - pd

                sc = surplus * et
                if sc > pba:
                    sc = pba
                head = bm - e
                if head < 0.0:
                    head = 0.0
                if sc > head:
                    sc = head
                charge_ac = sc * iet
                e += sc
                surplus -= charge_ac

                pdis = gap if gap < pbm else pbm
                avail = et * e
                if pdis > avail:
                    pdis = avail
                e -= pdis * iet
                if e < 0.0:
                    e = 0.0

                headt = tk - h
                if headt < 0.0:
                    headt = 0.0
                headt *= se
                spare = em - pd
                pextra = surplus if surplus < spare else spare
                if pextra > headt:
                    pextra = headt
                if pextra < 0.0:
                    pextra = 0.0
                hextra = pextra * isec
                h += hextra
                curtail = surplus - pextra

                hel = (pd + pdis) * isec
                deficit = dem - hel
                if deficit < 0.0:
                    deficit = 0.0
                hout = deficit if deficit < h else h
                h -= hout
                u += deficit - hout

                gsum += gen
                csum += charge_ac
                dsum += pd
                esum += pextra
                pdis_sum += pdis
                cut_sum += curtail
                hel_sum += hel
                hextra_sum += hextra
                hout_sum += hout
                dem_sum += dem
            unmet[i] = u
            e_out[i] = e
            h_out[i] = h
            gen_tot[i] = gsum
            charge_tot[i] = csum
            direct_tot[i] = dsum
            extra_tot[i] = esum
            dis_tot[i] = pdis_sum
            curtail_tot[i] = cut_sum
            h_el_tot[i] = hel_sum
            h_extra_tot[i] = hextra_sum
            h_out_tot[i] = hout_sum
            demand_tot[i] = dem_sum
        return (
            unmet,
            e_out,
            h_out,
            gen_tot,
            charge_tot,
            direct_tot,
            extra_tot,
            dis_tot,
            curtail_tot,
            h_el_tot,
            h_extra_tot,
            h_out_tot,
            demand_tot,
        )

else:  # pragma: no cover - placeholder names for import errors

    def kernel_costs(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ImportError("numba is not installed; install the 'fast' extra")

    def kernel_balance(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ImportError("numba is not installed; install the 'fast' extra")
