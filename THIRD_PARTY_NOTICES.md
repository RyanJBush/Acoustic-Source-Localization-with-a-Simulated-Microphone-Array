# Third-party notices

This repository contains no vendored third-party code. The dependencies below are installed from PyPI with `requirements-lock.txt` and are not redistributed here. Each license was read from the installed package's metadata and license file.

| Package | Version | License | Use |
|---|---|---|---|
| pyroomacoustics | 0.10.1 | MIT (Copyright (c) 2014-2017 EPFL-LCAV) | Image-source room simulation |
| numpy | 2.3.2 | BSD-3-Clause | Numerics |
| scipy | 1.16.1 | BSD-3-Clause | Signal processing (filters) |
| matplotlib | 3.10.5 | Matplotlib License (PSF-based, BSD-compatible) | Figures |
| psutil | 7.2.2 | BSD-3-Clause | Memory monitoring and resource gates |
| pytest | 8.4.1 | MIT | Tests |
| contourpy 1.4.0, cycler 0.12.1, kiwisolver 1.5.1, python-dateutil 4.0.0, pygments 2.21.0, colorama 0.4.6 | as listed | BSD | Transitive |
| fonttools 4.69.1, pyparsing 3.3.3, iniconfig 2.3.1, pluggy 1.7.0 | as listed | MIT | Transitive |
| pillow | 13.0.0 | MIT-CMU (HPND) | Transitive (matplotlib) |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | Transitive |
| cython | 3.3.2 | Apache-2.0 | Transitive (pyroomacoustics) |
| tzdata | 2026.6 | Apache-2.0 | Transitive |

The algorithms (GCC, GCC-PHAT, SRP-PHAT, least-squares DOA, the image-source method, Schroeder integration and the bootstrap) are published methods, cited in the README. No external audio dataset is used: every signal is synthesized from seeded random generators.
