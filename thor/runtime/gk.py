import tiles,fastglu
from unittest.mock import patch
def configure(stack,a):
    gate=tiles.Gate('tile128k128',2,2)
    stack.enter_context(patch.object(fastglu,'cached_gate',lambda:gate))
    return a
