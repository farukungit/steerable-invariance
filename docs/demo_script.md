# Demo script (2-3 minutes)

Before starting the recording:
```bash
python app.py --ckpt checkpoints/steerable_s0/model.pt --results results/steerable_s0
```
Use any trained checkpoint. Open http://127.0.0.1:7860 with all controls on *Ignore* and all
sliders at identity.

**0:00-0:20 What this is.** "This is one network, `f(x; c)`. Six switches decide, at test
time, which image changes the embedding ignores and which it responds to. The weights stay
the same throughout the demo. Switching changes the FiLM modulation in every block."

**0:20-0:50 Ignore vs respond, one transformation.** Move the rotation slider to 30°.
- Under Ignore, the rotation bar stays short and the neighbours look like the original
  query.
- Flip rotation to Respond. The bar grows, and the readout shows the decoded angle, close to
  30°. The neighbours now include rotated images.

"The same input and the same weights give a different representation."

**0:50-1:20 Non-interference.** Keep rotation on Respond and set hue to 0.3.
- With hue on Ignore, the hue bar stays short and the rotation readout is unchanged.
- Flip hue to Respond. Hue moves, and the rotation bar and readout stay where they were.

Point at the heatmap: "These are measured on held-out pairs. Rows are the flipped bit and
columns the affected factor. The diagonal is the intended effect; off-diagonal cells are
interference, which we report as measured."

**1:20-1:50 A setting never seen in training.** Choose 001100 (translation and hue Respond,
everything else Ignore). The banner marks it as held out. The bars and the I/S table row
behave like those of a training setting: "Compositional generalisation. These 8 of the 64
settings were never sampled in training."

**1:50-2:30 The Designer.** In a terminal:
```bash
python -m designer.run --text "ignore brightness, respond to hue, rotation switchable, 1 hour on a T4" --dry-run
```
Scroll through `design_report.md`:
- every decision with its reason (mask only when geometry is involved, fixed vs switchable
  bits, width and epochs from the budget);
- the held-out policy;
- the verify/fix plan on validation pairs.

Without `--dry-run`, the same command trains, checks the targets and applies at most two
fix rounds.

**2:30-2:50 Close.** "Claims are tied to held-out numbers. The I/S table and heatmap come
from `sinv.evaluate`, the baselines and three seeds from `sinv.aggregate`, and limitations
such as residual decodability of ignored factors are in the tech note."
