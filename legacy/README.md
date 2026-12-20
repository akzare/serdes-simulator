# Legacy notebooks

| File | What it is |
|---|---|
| `serdes_model.ipynb` | Tutorial-style notebook: channel model, signal and eye classes, PRBS, transmitter and receiver, an IEEE 802.3ck channel example, CTLE / FFE / DFE, LMS, BER simulation |
| `serdes_model_sim.ipynb` | Larger exploratory notebook: CTLE design and tuning, LMS FFE/DFE, MLSE, adaptive slicer, and a KP4 experiment |

These notebooks are historical references, not supported tutorials. Their saved outputs and execution counts have been cleared; selected code and text were changed to fix known defects, remove stale artifacts, and document provenance. They have not been made runnable as a clean-kernel workflow. Use the tested tutorials in `../notebooks/` instead.

* The refactor and its scope: [`../docs/MIGRATION_GUIDE.md`](../docs/MIGRATION_GUIDE.md).
* Provenance and third-party notices: [`../docs/PROVENANCE.md`](../docs/PROVENANCE.md) and [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
* The archived RS experiment uses the external `reedsolo` package; install its optional dependency from [`requirements.txt`](requirements.txt) if you explore that cell. Its source is not vendored here.
* RF PA/DPD experiments are outside the wireline SerDes tutorials and are kept in [`serdes_model_rf_pa_dpd.ipynb`](serdes_model_rf_pa_dpd.ipynb).
