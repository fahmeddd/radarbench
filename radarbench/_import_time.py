"""When RadarBench was imported, in nanoseconds since the epoch (imported first by the package).

The detection cache (:mod:`radarbench.validation._cache`) hashes the package's source files from disk.
That describes the code in memory only if no file changed after this moment, so the cache switches
itself off when one did.
"""

import time

IMPORT_TIME_NS = time.time_ns()
