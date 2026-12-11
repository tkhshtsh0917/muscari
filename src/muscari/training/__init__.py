"""Train sparse retrievers: losses, schedules, a divergence guard and caps on the size of a sparse vector.

``muscari.training.caps`` needs PyTorch only and ``muscari.training.guard`` Transformers only; the
losses and schedules need the ``retrieval`` extra: ``pip install "muscari[retrieval]"``.
"""
