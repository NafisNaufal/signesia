"""Environment-stage smoke tests only.

The tests intentionally do not import extraction implementation that has not
yet been written. They verify the target interpreter and package metadata.
"""

import sys


def test_python_target_is_310():
    assert sys.version_info[:2] == (3, 10)


def test_package_imports():
    import bisindo_reproduction  # noqa: F401
    import bisindo_reproduction.evaluation  # noqa: F401
    import bisindo_reproduction.extraction  # noqa: F401
    import bisindo_reproduction.processing  # noqa: F401
    import bisindo_reproduction.visualization  # noqa: F401
