# Build log

Built with AI assistance. Summary of the steps and decisions:

1. **Problem selection.** Screened three ideas against published work (TinyML predictive maintenance,
   LLM firmware with hardware-in-the-loop, budget-gated firmware generation). The first two were crowded.
2. **Novelty check.** Found Embedded-Arena (arXiv 2606.16190), which weakened the budget-gate idea.
   Kept it as a deliberately modest, hardware-free tool and documented that in the README.
3. **Design.** Profiles, analyzer, agent loop and LLM backends are separate modules so the compile and
   measure stage can be swapped for a real ARM toolchain or hardware measurements.
4. **Demo without a key.** A scripted mock model replays three attempts so the loop can be shown offline.
   It is labelled as a mock everywhere it appears.
5. **Finding during testing.** `-Os` deleted unused stack arrays, so the first demo reported a tiny stack
   frame. The demo arrays are now `volatile`. This is a real limitation of compiler-based stack
   measurement worth noting.
