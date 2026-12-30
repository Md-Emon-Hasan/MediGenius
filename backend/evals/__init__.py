"""
MediGenius — evals/
Offline evaluation harness. Separate from app/ on purpose: it is tooling, not
production code, and its dependencies are pinned in requirements-eval.txt so they
can never downgrade the application's own pins.

Two phases, deliberately split (see evals/store.py):
  generate — spends API calls, checkpoints every single unit to disk
  score    — pure function over what generate wrote; zero API calls
"""
