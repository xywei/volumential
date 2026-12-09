"""Per-wrangler reuse of List 1 near-field evaluators.

Both wrangler backends evaluate List 1 through a
:class:`~volumential.list1.NearFieldFromCSR`. The evaluator keeps its
generated kernel, its OpenCL executors and its single-table level check on
the instance, so building a new one on every call throws all three away.
:func:`get_list1_evaluator` keeps one evaluator per distinct set of
constructor inputs on the wrangler and hands it back on later calls.
"""

__copyright__ = "Copyright (C) 2026 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from collections import OrderedDict

import numpy as np


#: Most evaluators one wrangler keeps; the least recently used one goes first.
#: A solve needs one per output kernel, and one per split term with the
#: Helmholtz near-field split.
LIST1_EVALUATOR_CACHE_MAX = 64


def _freeze(value):
    """Return a hashable stand-in for *value* that keeps its type.

    Mappings, sequences, sets and NumPy arrays are converted; anything else
    must already be hashable, or :exc:`TypeError` is raised.
    """
    if isinstance(value, dict):
        items = [(_freeze(key), _freeze(val)) for key, val in value.items()]
        return ("dict", tuple(sorted(items, key=repr)))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_freeze(val) for val in value))
    if isinstance(value, (set, frozenset)):
        return ("set", frozenset(_freeze(val) for val in value))
    if isinstance(value, np.ndarray):
        return ("ndarray", value.dtype.str, value.shape, value.tobytes())
    hash(value)
    # The type keeps values that compare equal across types, such as 1, 1.0
    # and True, apart.
    return (type(value).__module__, type(value).__qualname__, value)


def list1_evaluator_key(
    evaluator_class, out_kernel, table_data_shapes, potential_kind, extra_kwargs
) -> tuple:
    """Return the reuse key for an evaluator built from these inputs.

    The key holds every constructor input of the evaluator: the class, the
    target kernel, ``potential_kind``, every item of *table_data_shapes* and
    every List 1 keyword argument. That is more than
    :meth:`~volumential.list1.NearFieldFromCSR.get_cache_key`, which identifies
    the generated kernel only: the table sizes and
    ``case_encoding_warn_tol`` do not enter the kernel, but the evaluator
    passes them at launch, so two evaluators that differ in them are not
    interchangeable.

    Raises :exc:`TypeError` if an input cannot be made hashable.
    """
    key = (
        evaluator_class,
        type(out_kernel),
        repr(out_kernel),
        out_kernel,
        _freeze(potential_kind),
        _freeze(dict(table_data_shapes)),
        _freeze(dict(extra_kwargs)),
    )
    hash(key)
    return key


def get_list1_evaluator(
    wrangler,
    out_kernel,
    table_data_shapes,
    *,
    potential_kind,
    extra_kwargs=None,
):
    """Return a :class:`~volumential.list1.NearFieldFromCSR` for these inputs.

    The evaluator is kept on *wrangler* (attribute ``_list1_evaluators``, an
    LRU of at most :data:`LIST1_EVALUATOR_CACHE_MAX` entries) and returned
    again for the same inputs, see :func:`list1_evaluator_key`. Inputs that
    cannot be made hashable get a new evaluator every call, as before.
    """
    from volumential.list1 import NearFieldFromCSR

    if extra_kwargs is None:
        extra_kwargs = {}

    def build():
        return NearFieldFromCSR(
            out_kernel,
            table_data_shapes,
            potential_kind=potential_kind,
            **extra_kwargs,
        )

    try:
        key = list1_evaluator_key(
            NearFieldFromCSR,
            out_kernel,
            table_data_shapes,
            potential_kind,
            extra_kwargs,
        )
    except TypeError:
        return build()

    cache = getattr(wrangler, "_list1_evaluators", None)
    if cache is None:
        cache = OrderedDict()
        wrangler._list1_evaluators = cache

    evaluator = cache.get(key)
    if evaluator is not None:
        cache.move_to_end(key)
        return evaluator

    evaluator = build()
    cache[key] = evaluator
    while len(cache) > LIST1_EVALUATOR_CACHE_MAX:
        cache.popitem(last=False)
    return evaluator


# vim: filetype=pyopencl.python:fdm=marker
