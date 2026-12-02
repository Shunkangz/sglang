"""Live code update for a running development engine (draft).

Design: DESIGN_live_update_three_layers.html. This draft covers how an edit
gets its level and how a function body is swapped. It is not wired into the
engine: there is no control operation, no stage re-run and no warm restart yet.

    differ.py     which functions changed, by qualified name; refuses the rest
    recorder.py   which startup stages each function ran in (sys.monitoring)
    table_check.py whether the recorder's stage table still matches the source
    plan.py       joins the two on "<file>::<qualname>" and picks the level
    swap.py       replaces the code objects of the changed functions in place
    __main__.py   `python -m sglang.srt.live_update stages | verify | summary | check`
    site/         a sitecustomize shim that arms the recorder in every process

Every module here uses the standard library only, so the recorder can start
before anything else of sglang is imported.
"""
