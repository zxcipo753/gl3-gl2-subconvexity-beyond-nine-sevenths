# Beyond 9/7 for GL(3) × GL(2) in the GL(2) spectral aspect

**Peiwei Wu and Qian Peng** · December 28, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the preprint](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py)

For a fixed level-one Hecke–Maass cusp form $\pi$ on $\mathrm{SL}_3(\mathbb Z)$ and a level-one Hecke–Maass cusp form $f$ on $\mathrm{SL}_2(\mathbb Z)$ of Laplace eigenvalue $1/4+k^2$, the preprint proves

$$
|L(1/2,\pi\times f)|\ll_{\pi,\varepsilon} k^{9/7-\eta+\varepsilon}
\qquad (k\ge 1).
$$

The saving $\eta>0$ is absolute and existential. The implied constant may depend on $\pi$ and $\varepsilon$. The argument includes non-self-dual forms. The exponent $5/4$, the Weyl exponent $1$, and a hybrid bound of the improved strength remain open in this generality.

[Aolin Han’s December 2026 preprint](https://arxiv.org/abs/2612.09870) gives the prior $9/7$ benchmark. Sections 2–4 prove the averaged matrix estimate. Sections 5–6 derive the scaled delta identity, complete sums, transform estimates, and coarse bound without assuming Han’s subconvexity theorem. Section 7 applies the matrix estimate to the remaining frequencies.

## Reproduction

Run these commands from the directory containing `main.tex`. Check the distributed files before rebuilding, since PDF metadata may change on recompilation.

```sh
shasum -a 256 -c SHA256SUMS.txt
OMP_NUM_THREADS=1 python3 -B verify.py
/opt/homebrew/bin/tectonic main.tex
```

The script requires Python 3 with assertions enabled, NumPy, SymPy and mpmath. The tested package versions were 1.24.4, 1.13.3 and 1.3.0, respectively. The bibliography is included in the LaTeX source.

## What the script checks

| Part of the proof | Finite checks |
| --- | --- |
| Sections 2–4 | Symbolic derivatives, two finite-field tests of the radical product, numerical second variations, paired translations and small matrix examples |
| Sections 5–6 | Delta and character identities at finite moduli, progression bounds, gamma ratios, stationary values and parameter inequalities |
| Section 7 | Grid restrictions, coefficient concentration and the exponents in the final block estimate |

The script reads no external files. Its final block saving applies before subpower losses and does not give a numerical value of $\eta$. Uniform sublevel bounds, Poisson localization, asymptotic estimates and the limiting argument rely on the written proof.

The [citation file](CITATION.cff) identifies the companion software. The [deposit metadata](.zenodo.json) describes the preprint.

## Lean 4 companion archive (partial formalization)

Version `1.0.1` adds the Stage-1 Lean 4 companion archive `gl3-gl2-subconvexity-lean4-v101.tar.gz`, verified across four independent kernel gates without custom axioms (63 audited root declarations; see `SCOPE.md` inside the archive).
