"""Allow ``python -m brainlite ...`` to start the command-line interface."""

import sys

from brainlite.cli import main


sys.exit(main())
