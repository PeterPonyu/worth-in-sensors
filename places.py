"""Where data lie: in the folder that DATA_FOLDER names."""
import os
from pathlib import Path

DATA = Path(os.environ.get('DATA_FOLDER', 'data'))


def winds():
    import winds
    winds.HOME = DATA / 'ncep-reanalysis2-wind'
    return winds.HOME
