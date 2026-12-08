'''
Paths and sessions shared by the run_*.py scripts.
Set the paths for your copy of the data here, or (to keep them out of git) in a file config_local.py next to this
one that redefines DATA_DIR / KS_DIR / MAT_PATH / RESULTS_DIR; it is imported at the end and is git-ignored.
'''
DATA_DIR = '/path/to/anesthesiaLvrOdd'
KS_DIR = DATA_DIR + '/kilosort/{date}/kilosort4'       # Kilosort 4 output of each session (date = YYYYMMDD)
MAT_PATH = DATA_DIR + '/mat/{session}.mat'             # v7.3 .mat with trialInfo
RESULTS_DIR = '/path/to/results'   # intermediate results (per-session fits); figure data go to data/

SESSIONS = [
    'SPOCK_Ketamine_20210707', 'SPOCK_Ketamine_20210712', 'SPOCK_Ketamine_20210715', 'SPOCK_Ketamine_20210722',
    'SPOCK_Ketamine_20210727', 'SPOCK_Ketamine_20210730', 'SPOCK_Ketamine_20210909',
    'PEDRI_Ketamine_20220106', 'PEDRI_Ketamine_20220111', 'PEDRI_Ketamine_20220113', 'PEDRI_Ketamine_20220124',
    'PEDRI_Ketamine_20220209', 'PEDRI_Ketamine_20220217', 'PEDRI_Ketamine_20220222',
]

try:                                                   # local paths, not committed (see .gitignore)
    from config_local import *                         # noqa: F401,F403
except ImportError:
    pass
