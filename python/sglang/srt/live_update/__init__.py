"""Live code update: swap edits into a running engine.

Development only, behind ``--enable-live-update``. An edit gets one of two
answers: a live update swaps function bodies in the rank processes and rebuilds
the state built from them; a warm restart starts the rank and detokenizer
processes again from the edited tree while the HTTP process keeps the port.

    recorder.py     functions used during scoped resource builds, per process
    stage_checks.py static CI checks for stage markers and startup boundaries
    source_tree.py  the engine-owned copy of the source tree and digests
    git_changes.py  optional local checkout comparison against the active tree
    differ.py       identify changed bodies and refuse structural edits
    plan.py         the level and artifact invalidation flags of an edit
    manager.py      parent coordinator and rank-side lockstep steps
    scheduler.py    what the rank updater calls on a rank's Scheduler
    swap.py         replace code objects in place, keep an undo list
    stages.py       release the CUDA graphs, reset memos, re-run capture
    kernels.py      build kernels aside at prepare, switch them in at commit
"""
