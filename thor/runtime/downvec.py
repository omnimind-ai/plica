from functools import partial
from vec import configure as impl
configure=partial(impl,gate=None,lower=(512,1))
