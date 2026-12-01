# BESS Numerical Methods — Interpolation & Energy Integration

A Python-based numerical methods project applying polynomial interpolation and numerical integration to real Battery Energy Storage System (BESS) operational data.

The project compares local Lagrange interpolation, natural cubic splines, the composite trapezoidal rule and Simpson's 1/3 rule to reconstruct battery power profiles, estimate charging and discharging energy, and investigate an energy-based State of Charge (SOC) estimation.

**Project status: Completed — University Numerical Methods Project**

---

## 1. Project Overview

Battery Energy Storage Systems (BESS) play an important role in modern energy systems by storing electricity when it is available and supplying it when required.

The operation of a battery can be studied through its power profile over time. However, measurements are discrete, while energy exchange is a cumulative quantity obtained by integrating power over time.

This project applies numerical methods to a real operational dataset to investigate:

- How accurately can battery power be reconstructed between sampled measurements?
- How do different interpolation methods compare?
- How accurately can charging and discharging energy be calculated?
- How do the trapezoidal and Simpson integration methods compare?
- How do numerical errors and modelling assumptions affect an energy-based SOC estimation?

The objective is to study and compare numerical methods in an engineering application, rather than develop a complete industrial Battery Management System (BMS) or Energy Management System (EMS).

## 2. Objectives

The main objectives are:

1. Inspect and preprocess the BESS operational dataset.
2. Apply local polynomial interpolation using the Lagrange method.
3. Apply natural cubic spline interpolation.
4. Compare interpolation accuracy at different sampling intervals.
5. Calculate charging and discharging energy using numerical integration.
6. Compare the composite trapezoidal rule and Simpson's 1/3 rule.
7. Explore the effect of numerical integration on SOC estimation.
8. Interpret the results and identify numerical and data-related limitations.

## 3. Dataset

The project uses the **PV_Battery_EMS_Operational_Dataset (2019)**.

Dataset reference:

- Repository: [Mendeley Data](https://data.mendeley.com/)
- DOI: [10.17632/p4bvdjrgzr.2](https://doi.org/10.17632/p4bvdjrgzr.2)

### Dataset characteristics

| Characteristic | Description |
|---|---|
| Period | 13 February – 22 December 2019 |
| Valid daily files | 254 |
| Observations | 365,760 |
| Nominal time resolution | 1 minute |
| Battery capacity used | 30.72 kWh |
| Battery power range | −16.30 to +41.15 kW |
| SOC reference range | 0–100% |

The dataset contains daily CSV files with battery, photovoltaic, load and grid-related operational variables.

### Main variables

| Variable | Description | Unit |
|---|---|---|
| `TIME` | Measurement timestamp | Date/time |
| `P_BAT` | Battery power | kW |
| `P_PV` | Photovoltaic power | kW |
| `LOAD` | Load consumption | kW |
| `P_GRID` | Grid exchange power | kW |
| `SOC_REAL` | Dataset reference SOC | % |
| `ESS_MAX` | Nominal battery capacity | kWh |

**Power sign convention:**

- `P_BAT < 0`: Battery charging.
- `P_BAT > 0`: Battery discharging.

The original dataset is not included in this repository. Users must obtain it from its source and configure the local data directory before executing the complete pipeline.

The dataset contains missing calendar days. These gaps are important when interpreting annual energy integration and SOC results.

## 4. Numerical Methods

### 4.1 Local Lagrange Polynomial Interpolation

A local polynomial of degree 3 is constructed using four neighbouring data points.

The interpolation polynomial is:

\[
P_3(t)=\sum_{i=0}^{3}P_iL_i(t)
\]

where:

\[
L_i(t)=\prod_{\substack{j=0\\j\neq i}}^{3}
\frac{t-t_j}{t_i-t_j}
\]

The local approach avoids constructing a single high-degree polynomial over the entire dataset.

### 4.2 Natural Cubic Spline Interpolation

The cubic spline constructs piecewise cubic polynomials:

\[
S_i(t)=a_i+b_i(t-t_i)+c_i(t-t_i)^2+d_i(t-t_i)^3
\]

The spline ensures continuity of the function and its first two derivatives.

Natural boundary conditions are imposed:

\[
S''(t_0)=S''(t_n)=0
\]

### 4.3 Composite Trapezoidal Integration

Battery energy is calculated from:

\[
E=\int_{t_0}^{t_n}P(t)\,dt
\]

The composite trapezoidal approximation is:

\[
E_{\mathrm{trap}}=
\sum_{i=0}^{n-1}
\frac{P_i+P_{i+1}}{2}(t_{i+1}-t_i)
\]

Its global error is generally of order \(O(h^2)\) under the usual smoothness and uniform-grid assumptions.

### 4.4 Composite Simpson's 1/3 Rule

For a uniform grid with an even number of subintervals:

\[
E_{\mathrm{Simpson}}=
\frac{h}{3}
\left[
P_0+P_n+
4\sum_{\text{odd }i}P_i+
2\sum_{\text{even interior }i}P_i
\right]
\]

Its global error is generally of order \(O(h^4)\) under the usual smoothness and uniform-grid assumptions.

The implementation also contains handling for non-uniform time intervals and an odd number of subintervals. The theoretical conditions of the classical Simpson formula should therefore be distinguished from the implementation's generalised cases.

## 5. Experimental Methodology

### Interpolation experiment

The original one-minute data is used as a reference.

The experiment:

1. Selects a representative continuous period in July 2019.
2. Subsamples the reference data at 5, 10 and 15-minute intervals.
3. Reconstructs the intermediate values using both interpolation methods.
4. Compares reconstructed values against the original one-minute observations.
5. Evaluates the errors using MAE, RMSE, maximum absolute error and mean bias.

### Integration experiment

Battery power is separated into charging and discharging components.

The energy of each component is integrated independently using:

- Composite trapezoidal integration.
- Simpson's 1/3 integration.

A continuous period from 1–6 July 2019 is used for the main energy comparison.

Annual calculations are treated cautiously because the dataset does not contain continuous measurements for every calendar day.

### SOC exploration

An energy-balance model is used to estimate SOC from cumulative charging and discharging energy.

The study compares ideal efficiency assumptions and additional efficiency scenarios.

This is an exploratory model, not a validated industrial SOC estimator.

## 6. Main Results

### 6.1 Interpolation comparison

| Sampling interval | Method | MAE (kW) | RMSE (kW) |
|---|---|---:|---:|
| 5 min | Local Lagrange | 1.21 | 3.68 |
| 5 min | Natural cubic spline | 1.26 | 3.80 |
| 10 min | Local Lagrange | 1.76 | 4.70 |
| 10 min | Natural cubic spline | 1.83 | 4.85 |
| 15 min | Local Lagrange | 1.94 | 4.85 |
| 15 min | Natural cubic spline | 2.01 | 4.99 |

**Interpretation:**

- Local Lagrange gives slightly lower MAE and RMSE for all tested sampling intervals.
- The difference between the two methods is relatively small.
- Errors increase as the sampling interval becomes larger.
- Maximum errors remain significant, indicating that rapid power variations are more difficult to reconstruct.

For the tested dataset and validation procedure, local Lagrange provides the better average reconstruction accuracy, while cubic splines provide a smooth piecewise representation.

### 6.2 Energy integration comparison

For the continuous period of 1–6 July 2019:

| Energy quantity | Approximate result |
|---|---:|
| Charging energy | 192 kWh |
| Discharging energy | 180 kWh |

The difference between trapezoidal and Simpson integration results is below 0.1% for this period.

**Interpretation:**

Both numerical integration methods provide very similar energy estimates for this continuous period.

The annual unsegmented Simpson calculation, however, produces an artificial jump of approximately +25,000 kWh due to large time gaps between available measurements.

This is a data-continuity problem, not a physically meaningful energy exchange. Annual integration must therefore be segmented at missing periods before its results can be considered reliable.

### 6.3 SOC estimation

The SOC experiment demonstrates the limitations of a simple cumulative energy-balance approach over a long, discontinuous dataset.

Some estimated SOC trajectories move outside the physical interval of 0–100%, and the associated error metrics become extremely large.

**Interpretation:**

- Numerical integration errors accumulate over time.
- Missing periods can introduce artificial energy contributions.
- Capacity and efficiency assumptions influence the estimated SOC.
- A long-term open-loop estimate requires reliable initial conditions and periodic correction.

The SOC experiment is consequently retained as an exploratory analysis and a discussion of model limitations, not as a validated SOC prediction method.

## 7. Limitations

The following limitations must be considered when interpreting the results:

- Missing calendar days prevent direct continuous annual integration.
- Interpolation accuracy depends on the sampling interval and the dynamic behaviour of battery power.
- High maximum interpolation errors reveal difficult transient regions.
- The SOC calculation uses a simplified energy-balance model.
- The capacity and efficiency assumptions must be consistent with the measurement location.
- The project does not implement a complete battery electrochemical model or industrial BMS.
- The results are based on a specific dataset and experimental period and should not be generalised to every BESS.

## 8. Conclusion

This project demonstrates the practical application of numerical interpolation and integration methods to battery energy storage data.

Local Lagrange interpolation provides slightly better average reconstruction accuracy than natural cubic splines in the tested experiments. Trapezoidal and Simpson integration produce very similar energy results over the selected continuous period.

The annual analysis and SOC experiment also demonstrate that numerical accuracy depends on data continuity, physical assumptions and appropriate model validation—not only on the mathematical method selected.

The project provides a comparative numerical study of real BESS operational data and highlights the importance of selecting numerical methods according to the characteristics and limitations of the application.

---

## Project Status

**Completed — University Academic Project**

The repository is retained as a documented academic and engineering portfolio project. No further development is currently planned.

## Author

**Ahmed Lahami**

GitHub: [AhmedLahami](https://github.com/AhmedLahami)

Project repository: [BESS-interpolation](https://github.com/AhmedLahami/BESS-interpolation)
