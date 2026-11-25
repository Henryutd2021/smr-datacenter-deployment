#!/usr/bin/env python
"""Run all national policies, cases and full MC with the private-cost objective."""
from smr_dc_learning.integrated.suite import main

if __name__ == '__main__':
    raise SystemExit(main('private_cost'))
