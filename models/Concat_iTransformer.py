# -*- coding: utf-8 -*-
"""
Naive concatenation baseline.

This intentionally uses the original iTransformer backbone without any special
exogenous-variable module. When called with features=MS and channels
[temp, rain, rh, target], the model treats environmental variables as ordinary
input channels. exp_long_term_forecasting selects the last output channel as the
forecast target.
"""
from models.iTransformer import Model
