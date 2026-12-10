# Gittins Index for the Finite-Horizon Discounted Beta–Bernoulli Bandit

Supplementary code for *Strict Monotonicity of Fixed-Policy Reward Ratios in a Beta-Bernoulli One-Armed Bandit: An Application to the Finite-Horizon Gittins Index*, by Pavlos Panoutsopoulos.

| File | Purpose |
|---|---|
| `algorithm1.py` | Implements **Algorithm 1** of the paper. It computes the finite-horizon Gittins index and the policy thresholds using exact rational arithmetic. |
| `modified_algorithm.py` | Implements the modification in Section 6.3. It searches for a policy using floating-point arithmetic, reevaluates that policy exactly, and certifies the index with an exact Bellman check. |
| `check_tables.py` | Runs the experiments for Tables 1–4 and prints the results for comparison with the paper. It uses a parameterized implementation of Algorithm 1 and calls `modified_algorithm.py` for Table 4. All experiment inputs are included in the code. |

## Quick start

Keep the three Python files in the same folder and run the commands below from that folder. The experiments were tested with Python 3.12.16.

To reproduce **Table 1 only**, run the following command. Tables 1–3 require only the Python standard library.

```sh
python check_tables.py --table 1
```

To run **all four experiments**, use the commands below on Linux or Windows. Table 4 uses SciPy for the HiGHS dual simplex solver and psutil to pin the benchmark to one logical CPU.

```sh
python -m pip install scipy==1.17.0 psutil
python check_tables.py
```

## Select a table

| Table | Command | Output |
|---|---|---|
| 1 | `python check_tables.py --table 1` | Index, exact Bellman residual, and lower endpoint of the independently certified interval for each prior and horizon, at discount 0.99. |
| 2 | `python check_tables.py --table 2` | Number of nonempty policy updates for each discount and prior. The three count columns correspond to horizons 32, 128, and 512. |
| 3 | `python check_tables.py --table 3` | Sign checks in the geometric and state-by-state searches and the percentage reduction. Counts include the final empty round. The script checks that the two searches propose identical thresholds in every round. |
| 4 | `python check_tables.py --table 4` | Median runtimes in milliseconds for Algorithm 1, the modified algorithm, and HiGHS. The output also reports exact fallbacks and the maximum absolute difference between HiGHS and the exact index. |

Each command prints its results to the terminal. To save all four tables or just one table as plain text, redirect the output to a file:

```sh
python check_tables.py > all_tables.txt
python check_tables.py --table 1 > table_1.txt
```

## Reading the results

For Table 1, the script prints the index to 15 decimal places, the Bellman residual evaluated at the exact index, and the lower endpoint to 22 decimal places. For every row it independently checks that the exact Bellman residual is zero at the computed index and that its sign changes across the reported interval of width `10^-22`.

For Table 4, each configuration has one untimed warm-up round followed by nine timed rounds. All three methods run in each round, and each method runs first, second, and third three times. The script reports the median of the nine measurements for each method. The modified algorithm's time includes exact policy reevaluation and Bellman certification. The HiGHS time includes building and solving the sparse linear program.

The timings in the paper came from the original benchmark scripts, run in a remote Linux environment on one logical CPU of an AMD EPYC 9V74 with Python 3.12.16 and SciPy 1.17.0. This release reruns the same configurations and timing protocol using the implementations supplied here. Medians and relative speeds may vary with the hardware, software environment, and implementation.

## Compute a single index

Run either implementation directly for the example with horizon 100, prior Beta(1,1), and discount 0.95:

```sh
python algorithm1.py
python modified_algorithm.py
```

Both examples display the index in decimal form. To run the exact algorithm for another case, edit `N`, `prior_alpha`, `prior_beta`, and `c` at the top of `algorithm1.py`, then run the file again. Keep `N` as a Python integer and supply both prior parameters and the discount as `Fraction` objects. For example, use `Fraction("2")`, `Fraction("5")`, and `Fraction("0.99")` for a Beta(2, 5) prior and a discount of 0.99. The table runner has its own experiment parameters, so changing the standalone example does not change the published table configurations.
