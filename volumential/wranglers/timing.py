__copyright__ = "Copyright (C) 2017 - 2018 Xiaoyu Wei"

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

__doc__ = """Timing-future adapter for the boxtree FMM driver.
"""


import math

import pyopencl as cl


class SumpyTimingFuture:
    """The timing handle boxtree's FMM driver expects from a wrangler stage.

    Calling it waits for the stage's OpenCL commands and returns a duration in
    seconds, read from the OpenCL profiling counters of *queue*.

    - With *markers*, a ``(start, end)`` pair of :func:`pyopencl.enqueue_marker`
      events that the stage enqueued on *queue* before and after its work, it
      returns ``end.profile.end - start.profile.start``: the span on the device
      timeline from the start marker to the completion of the end marker. On
      an in-order queue that span holds every command the stage enqueued
      between the markers, and also the device's idle time between them, for
      example while the host generates code on the first call in a process.
      *events* are waited for but do not change the result.
    - Otherwise it returns the sum of the durations of *events*.

    A queue without
    :attr:`pyopencl.command_queue_properties.PROFILING_ENABLE`, a stage with
    neither events nor markers, or a device that does not report profiling
    information returns NaN (duration unavailable).
    """

    def __init__(self, queue, events, *, markers=None) -> None:
        self.queue = queue
        self.events = [evt for evt in events if evt is not None]
        if markers is not None:
            start, end = markers
            markers = (start, end)
        self.markers = markers

    def _profiling_enabled(self) -> bool:
        return bool(
            self.queue.properties & cl.command_queue_properties.PROFILING_ENABLE
        )

    def __call__(self) -> float:
        for evt in self.events:
            evt.wait()
        if self.markers is not None:
            for marker in self.markers:
                marker.wait()
        elif not self.events:
            return math.nan

        if not self._profiling_enabled():
            return math.nan

        try:
            if self.markers is not None:
                start, end = self.markers
                elapsed_ns = end.profile.end - start.profile.start
            else:
                elapsed_ns = sum(
                    evt.profile.end - evt.profile.start for evt in self.events
                )
        except cl.Error as exc:
            if exc.code != cl.status_code.PROFILING_INFO_NOT_AVAILABLE:
                raise
            return math.nan
        return elapsed_ns * 1.0e-9

# vim: filetype=pyopencl:foldmethod=marker
