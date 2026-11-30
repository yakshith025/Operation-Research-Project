# Presentation — CP 320 course-project presentation (LaTeX / Beamer)

Slides for the **EV Charging Network Optimization** project
(Yakshith Maddineni, SR 26080 · Kartikeya Gaur).

## Files
- `presentation.tex` — the full deck, 18 slides: title · outline · problem ·
  system model · objective (Z1–Z6) · constraints · RL representation & masking ·
  reward · policy network · training (REINFORCE+POMO) · worked example ·
  evaluation · results · analysis I (income/segment) · analysis II (demand/levers) ·
  summary · conclusion · future work.
- `figures/` — result figures copied from the formulation-4 report
  (`rl_training`, `milp_status_by_n`, `van_share_income`, `exp_tornado`, …).
- `logos/` — holds `iisc_logo.png` (official IISc seal, shown centred on the title
  slide). A second logo can be added back later — see `logos/README.txt`.

> **Beamer note:** a frame's body must **not** start with a `{…}` group — beamer
> would read it as a *subtitle* and drop it. Frames that need a frame-wide
> `{\footnotesize …}` start with `\relax{\footnotesize …}` for this reason.

## Build
From this `presentation/` folder, run **twice** (second pass fixes the slide numbers):

```
pdflatex presentation.tex
pdflatex presentation.tex
```

or, in one go:

```
latexmk -pdf presentation.tex
```

Output: `presentation.pdf` (16:9 widescreen).

## Style
- 16:9 aspect ratio, `pdflatex`-safe (no special fonts needed).
- Colour `headblue` RGB(38,70,120) and accent RGB(199,120,20) match the
  written reports, so figures from `../formulation_4/report/figures/`
  drop in cleanly.

## Adding slides
- New topic: `\section{Name}` (it appears in the **Outline** frame).
- New slide: `\begin{frame}{Title} ... \end{frame}`.
- A figure from the reports:
  `\includegraphics[width=\textwidth]{../formulation_4/report/figures/exp_tornado.pdf}`
