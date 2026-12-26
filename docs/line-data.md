# Line and continuum data

absrbrs is MIT-licensed, but it comes without line data, continuum coefficients or tables of collision-induced absorption and cross sections. You bring your own, and the terms of its
source apply to it, not absrbrs's licence.

| Source | Reader | Terms |
|---|---|---|
| [HITRAN](https://hitran.org) `.par` files | {meth}`absrbrs.LineList.from_hitran` | Free of charge; HITRAN asks its users to [cite it](https://hitran.org/citepolicy/). It states no licence, so don't assume that you may redistribute its records. |
| HITRAN tables downloaded with HAPI | {meth}`absrbrs.LineList.from_hapi` | As above, and cite HAPI. |
| [AER's line files](https://doi.org/10.5281/zenodo.3837549) (LBLRTM's), with line-mixing coefficients | {meth}`absrbrs.LineList.from_aer` | **For scientific and research purposes only.** Copies must keep AER's copyright notice and acknowledge AER. The files may not go into a proprietary or commercial product without AER's written consent. |
| [AER's MT_CKD water-vapour continuum](https://github.com/AER-RC/MT_CKD_H2O), `data/absco-ref_wv-mt-ckd.nc` | {meth}`absrbrs.WaterContinuum.from_mt_ckd` | **For scientific and research purposes only**, on the same terms as AER's line files. |
| AER's MT_CKD continua of CO₂, N₂ and O₂, in the file [`pyLBL/mt_ckd/mt-ckd.nc`](https://github.com/GRIPS-code/pyLBL/tree/main/pyLBL/mt_ckd) of GFDL's pyLBL | {meth}`absrbrs.CarbonDioxideContinuum.from_mt_ckd`, {meth}`absrbrs.CollisionInducedAbsorption.from_mt_ckd` | AER does not publish these coefficients as data, only in the source code of its models, which is **for scientific and research purposes only**, on the same terms as its line files. pyLBL's licence is LGPL-2.1; whether it covers AER's numbers is not for absrbrs to say, so follow AER's terms. |
| [HITRAN's collision-induced absorption](https://hitran.org/cia/) `.cia` files | {meth}`absrbrs.CollisionInducedAbsorption.from_hitran` | As HITRAN's `.par` files. HITRAN also encourages you to cite the original source of each data set you use, which its website lists. |
| [HITRAN's absorption cross sections](https://hitran.org/xsc/) `.xsc` files | {meth}`absrbrs.CrossSectionTable.from_hitran` | As HITRAN's `.par` files, and cite the source of each data set. |
| [LBLRTM's cross sections](https://github.com/AER-RC/cross-sections), `FSCDXS` and `xs/` | {meth}`absrbrs.CrossSectionTable.from_lblrtm` | They are a part of LBLRTM, whose licence is **for scientific and research purposes only**, on the same terms as AER's line files; their own repository states none. Many of them are HITRAN's data, so cite that too. |
| Your own arrays | {meth}`absrbrs.LineList.from_arrays`, {meth}`absrbrs.WaterContinuum.from_arrays`, {meth}`absrbrs.CarbonDioxideContinuum.from_arrays`, {meth}`absrbrs.CollisionInducedAbsorption.from_arrays`, {meth}`absrbrs.CrossSectionTable.from_arrays` | Those of wherever they came from. |

This is a summary, as of December 2026. Read the licence file that comes with AER's files, and
HITRAN's website, before you use them. The papers to cite are in {doc}`references`.

The tables that absrbrs does include, the TIPS-2021 partition functions and the isotopologues' masses
and abundances, are MIT-licensed too, and their notices are in the package.
