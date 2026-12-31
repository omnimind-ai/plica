from functools import partial
from twin import configure as base
configure=partial(base,gate=(128,5),lower=None)
