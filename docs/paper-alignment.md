# Paper and code alignment

The Python API follows Section 2, Equations (1)–(16). A **refinement pass** runs the LTC over the entire input sequence. [Paper](https://openreview.net/forum?id=zGqWYYr0Vc) · [Conference abstract](https://neurips.cc/virtual/2026/loc/sydney/poster/148250)

| Paper | Implementation |
| --- | --- |
| §§2.1–2.2, Eqs. (1)–(4) | The LTC cell starts each pass at zero and gets `[x_t, feedback]`. Every timestep receives the same per-sequence feedback vector. The final hidden state is the sequence representation. |
| §2.3, Eqs. (5)–(6) | IM starts as a detached copy of STM for each sequence. The final hidden state makes one cosine-softmax query to IM per pass at `beta_im`. |
| §2.4, Eqs. (7)–(10) | Classification uses predictive entropy from a linear auxiliary task head. Forecasting uses `‖z − previous_z‖ / (‖z‖ + ‖previous_z‖ + ε)` with `previous_z = 0` initially. A threshold enables gradient-free, soft-addressed Oja updates. Optional normalization applies to written IM slots. |
| §2.5, Eqs. (11)–(14) | Layer-normalized residuals are scaled, clipped, and novelty-masked. The scalar sigmoid gate blends the correction into one feedback vector per sequence. |
| §2.6, Eqs. (15)–(16) | One cosine-softmax STM query after all passes at `beta_stm`. The prediction head receives `[z, read, read - z]`. |

The implementation defaults to 16 slots, `beta_im=8.0`, and `beta_stm=0.25` as reported in Section 3. The default of four passes matches the UCI-HAR depth sweep and the long-sequence forecasting setting in Appendices A.3 and A.5. The remaining numerical defaults in `AMFLConfig` are reference settings. Forecasting uses normalized representation change as its novelty score. Auxiliary probe supervision and its weighting are training choices exposed to the caller.

The tests check the feedback, memory updates, and readout on synthetic inputs.
