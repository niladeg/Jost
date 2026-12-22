# Jost functions and Kramers rates

Connecting scattering resonances and stochastic escape: a teaching note with reproducible numerics.
Konstantin Gedalin, Scifold Ltd.

**Status:** not peer reviewed. The paper presents established theory with benchmark calculations; it claims no new result.

Paper: [PDF](jost-functions-and-kramers-rates.pdf) ([LaTeX source](jost-functions-and-kramers-rates.tex))

## Contents

| File | What it does |
|---|---|
| `jost.py` | Bound states, double-delta resonances, half-maximum widths, strong-barrier scaling, quartic mean first-passage times |
| `escape_spectrum.py` | Escape eigenvalues by Green inversion, shooting and Sturm counts; weak-noise corrections |
| `make_figures.py` | Regenerates the four figures from the reference JSON files |
| `jost-results.json`, `escape-spectrum-results.json` | Reference outputs used in the paper (computed, not experimental) |
| `figures/`, `tables/` | Figures and CSV extracts |
| `VALIDATION_NOTES.txt` | Numerical conventions and the limits of each check |

## Reproduce

Python 3.10 or newer:

```sh
pip install -r requirements.txt
python jost.py --json jost-results.json
python -O escape_spectrum.py
python make_figures.py
```

These overwrite the reference outputs and figures. `escape_spectrum.py` expects `jost-results.json` beside it.
Extended precision differs between platforms, so last digits may differ.

## Limits

No wavepacket evolution, complex scaling, stochastic-trajectory Monte Carlo or classroom study is included.

## Use of AI tools

OpenAI ChatGPT/Codex and Anthropic Claude assisted with derivations, code, numerical checks, literature searches, figures and text. The author is responsible for the content.

## License

Code (`*.py`): MIT, see `LICENSE`. Paper, figures, tables, data and documentation: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
