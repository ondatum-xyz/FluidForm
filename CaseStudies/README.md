# Case studies

Worked examples of what FluidForm does when it is pointed at a real design problem, written up with the numbers, the checks, and what did not work. They are narrower and more candid than the `Examples/` scripts: each says what was measured, what is only a model, and what is still open.

| Case study | What it shows |
|---|---|
| [A graded gyroid CPU cooler](cpu-cooler/README.md) | One implicit model, an adjoint optimiser driving a 38 000-cell lattice design, printability and socket-fit checks, and validation against a brute-force ray march. |
| [An organic two-tree micromixer for different viscosities and volumes](micromixer/README.md) | Two branching trees of round tubes, built and path-traced in FluidForm, whose diameters are optimised so two fluids of different viscosity deliver the wanted volume ratio at one shared pressure and mix in a short, narrowing channel; checked against a nodal network solve and a print-tolerance study. |

Each case study is a folder with a `README.md` and an `images/` folder, and says how to reproduce its numbers.
