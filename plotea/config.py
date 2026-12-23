"""
Where things are: derived from where the package sits, never written down.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import platformdirs

@dataclass(frozen=True)
class Paths:
    """
    The directories plotea reads from, and the cache it downloads into.

    A convenience for call sites -- a notebook, a test, a script -- and not a dependency
    the library reaches into: every function takes explicit paths and this only supplies a
    default when one is not given. The root is worked out from the installed package, so
    nothing carries anyone's home directory and a checkout somewhere else gets its own paths
    for free. Frozen, so a path cannot move under something that has already read half of it.

    Parameters
    ----------
    root : Path
        The repository root.

    Examples
    --------
    >>> PATH.styles / 'plotea.mplstyle'

    """

    root : Path

    @property
    def cache(self) -> Path:
        """
        Where data downloaded on first use is kept: ``$PLOTEA_CACHE_DIR``, else the user cache directory.

        Read afresh on every access, so a test or a notebook can point it elsewhere by setting
        the environment variable. Everything in it can be deleted: it is downloaded again
        when next needed.

        Examples
        --------
        >>> PATH.cache / 'hydrorivers'

        """
        env = os.environ.get('PLOTEA_CACHE_DIR')
        return Path(env).expanduser() if env else Path(platformdirs.user_cache_dir('plotea'))

    @property
    def styles(self) -> Path:
        """
        Matplotlib style sheets, including the one the journal rules are encoded in.

        Examples
        --------
        >>> plt.style.use(PATH.styles / 'plotea.mplstyle')

        """
        return self.root / 'styles'

    @classmethod
    def from_package(cls) -> 'Paths':
        """
        The paths belonging to this checkout of the package.

        ``plotea/config.py`` sits one level below the root, so the root is its parent's
        parent. An installed-not-editable copy has no repository above it, so ``styles``
        will not exist there; the example data is package data instead, found by
        ``plotea.example_datasets`` beside the code.

        Examples
        --------
        >>> Paths.from_package()

        """
        return cls(root=Path(__file__).resolve().parent.parent)

#: The paths for this checkout, for call sites that do not want to build their own.
PATH = Paths.from_package()
